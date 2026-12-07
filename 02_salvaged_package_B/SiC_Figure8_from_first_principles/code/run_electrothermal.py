#!/usr/bin/env python3
"""Run a disclosed quasi-static electrical / transient lattice-heat model.

The electrical solves are nonlinear 2-D Poisson + electron/hole continuity,
with Scharfetter-Gummel fluxes. This driver starts from a cold, fully on
400-V solution, then advances lattice heating to four microseconds. It does
not simulate gate capacitance, the rise time, avalanche, or failure.
"""
from pathlib import Path
import sys,os,json,csv,argparse,time
from dataclasses import asdict
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
for directory in [ROOT/'work_new_source/vendor',ROOT/'work_mos',ROOT/'work_fig8_jfet']:
    if directory.exists():sys.path.insert(0,str(directory))
if Path('/usr/lib/x86_64-linux-gnu/liblapack.so.3').exists():
    os.environ.setdefault('DEVSIM_MATH_LIBS','/usr/lib/x86_64-linux-gnu/liblapack.so.3:/usr/lib/x86_64-linux-gnu/libblas.so.3')
from thermal_fem import ThermalFEM,ThermalParameters


def export_standard(model):
    o=model.export()
    if 'heat_W_cm3' not in o:
        for key in ['Qconservative_W_cm3','Qedge_W_cm3','Qheat_W_cm3']:
            if key in o:o['heat_W_cm3']=o[key];break
    if 'heat_W_cm3' not in o:
        raise RuntimeError('A conservative electrical edge-power field is required')
    return o


def settle_cascode(model,resistance_ohm_cm,max_iterations=12):
    """Explicitly assumed ohmic LV-Si MOSFET in series, gate held fully on.

    Rprime has units ohm cm. A per-cm current times Rprime is the internal
    node voltage. The Si die is kept at 300 K and is not spatially simulated.
    """
    source=float(model.bias['source']);previous=None;derivative=getattr(model,'_cascode_derivative',1.)
    for k in range(max_iterations):
        # The internal node joins the JFET source, so use its outgoing current.
        # Drain and source currents differ if a gate supplies leakage current.
        current=float(-model.currents()['source'])
        target=max(0.,resistance_ohm_cm*current)
        error=source-target
        if abs(error)<1e-5:
            model._cascode_derivative=derivative
            return dict(VX_V=source,circuit_residual_V=error,circuit_iterations=k,
                        LV_power_W_cm=source*current)
        # f(VX)=VX-R'I(VX) is increasing on the ordinary conducting branch.
        # A safeguarded secant update avoids many small fixed-point iterations.
        if previous is not None and abs(source-previous[0])>1e-12:
            derivative=max(1.,(error-previous[1])/(source-previous[0]))
        previous=(source,error)
        source=max(0.,source-float(np.clip(error/derivative,-.5,.5)))
        model.solve_bias(vd=400.,vs=source,vg=0.)
    raise RuntimeError('Cascode resistor/current coupling did not converge')


def run(args):
    import devsim as ds
    args.out.mkdir(parents=True,exist_ok=True)
    def checked_newton(obj,equilibrium=False):
        if equilibrium:
            return ds.solve(type='dc',absolute_error=1e-6,relative_error=1e-8,maximum_iterations=80)
        info=ds.solve(type='dc',absolute_error=1e6,relative_error=1e-4,maximum_iterations=50,info=True)
        if not info.get('converged',False):
            raise RuntimeError('Electrical Newton iteration did not converge')
        obj.last_newton=info['iterations'][-1]
        eqs=[e for d in obj.last_newton['devices'] for r in d['regions'] for e in r['equations']]
        obj.max_potential_update=max([e['absolute_error'] for e in eqs if e['name']=='PotentialEquation'] or [0.])
        obj.max_carrier_update=max([e['absolute_error'] for e in eqs if e['name']!='PotentialEquation'] or [0.])
        if obj.max_potential_update>1e-7:
            raise RuntimeError('Potential Newton update exceeded 1e-7 V')
        # Preserve per-equation update information rather than confusing a
        # small relative error of vanishing minorities with physical accuracy.
        if not hasattr(obj,'_reported_newton_structure'):
            print('NEWTON_DIAGNOSTIC',json.dumps(obj.last_newton),flush=True)
            obj._reported_newton_structure=True
        return info
    if args.device=='mos':
        from mos2d_common import MOS2D
        MOS2D._solve=checked_newton
        model=MOS2D.from_checkpoint(args.checkpoint) if args.checkpoint else MOS2D(mesh_scale=args.mesh_scale)
        if not args.checkpoint:model.solve_bias(vg=20.,vd=400.)
    else:
        from jfet_dd import JFET2D
        JFET2D._solve=checked_newton
        model=JFET2D.from_checkpoint(args.checkpoint) if args.checkpoint else JFET2D(refinement=args.mesh_scale)
        if not args.checkpoint:model.solve_bias(vd=400.,vs=0.,vg=0.)
    o=export_standard(model)
    width=float(o['x_cm'].max()-o['x_cm'].min())
    cascode={}
    if args.device=='jfet' and args.lv_resistance_area>0:
        cascode=settle_cascode(model,args.lv_resistance_area/width)
        o=export_standard(model)
    p=ThermalParameters(substrate_depth_um=args.thermal_depth)
    thermal=ThermalFEM(o['x_cm'],o['y_cm'],o['triangles'],p)
    if not np.allclose(o['temperature_K'],p.ambient_K):
        raise ValueError('Start from the cold checkpoint for a new pulse')
    np.savez_compressed(args.out/'initial_fields.npz',**o)
    history=[];t=0.;dt=args.dt_us*1e-6;stop=args.duration_us*1e-6
    power_integral=0.;clock=time.monotonic()
    while t<stop-1e-15:
        this_dt=min(dt,stop-t)
        savedT=thermal.T.copy();saved_time=thermal.time_s
        saved_electrical=model._snapshot();oldT=o['temperature_K'].copy()
        saved_bias=dict(model.bias) if args.device=='jfet' else None
        try:
            stats=thermal.step(this_dt,o['heat_W_cm3'])
            candidate=thermal.electrical_temperature
            if np.max(np.abs(candidate-oldT))>80.:
                raise RuntimeError('Reduce timestep to resolve temperature variation')
            model.set_temperature(candidate)
            if args.device=='jfet' and args.lv_resistance_area>0:
                cascode=settle_cascode(model,args.lv_resistance_area/width)
            updated=export_standard(model)
        except Exception as exc:
            thermal.T=savedT;thermal.time_s=saved_time
            model._restore(saved_electrical)
            model.set_temperature(oldT,solve=False)
            if saved_bias is not None:
                model.bias=saved_bias
                for contact,value in saved_bias.items():
                    ds.set_parameter(device=model.name,name=contact+'_bias',value=value)
            dt=this_dt/2
            print('THERMAL_RETRY',t*1e6,dt*1e6,str(exc),flush=True)
            if dt<1e-9:raise
            continue
        o=updated;t=thermal.time_s
        currents=model.currents();current=float(currents['drain'])
        coords=np.column_stack([o['x_cm'],o['y_cm']]);tri=o['triangles']
        pos=coords[tri]
        area=.5*np.abs((pos[:,1,0]-pos[:,0,0])*(pos[:,2,1]-pos[:,0,1])-(pos[:,2,0]-pos[:,0,0])*(pos[:,1,1]-pos[:,0,1]))
        power_end=float(area@o['heat_W_cm3'])
        power_integral+=stats['power_W_cm']*this_dt
        stats.update(current_A_cm=current,average_current_density_A_cm2=current/width,
                     current_KCL_residual_A_cm=float(sum(currents.values())),
                     electrical_power_end_W_cm=power_end,max_J_A_cm2=float(o['J_A_cm2'].max()),
                     heat_input_integral_J_cm=power_integral,elapsed_s=time.monotonic()-clock,**cascode)
        if hasattr(model,'max_potential_update'):
            stats.update(max_potential_newton_update_V=model.max_potential_update,
                         max_carrier_newton_update_cm3=model.max_carrier_update)
        (args.out/'last_newton.json').write_text(json.dumps(model.last_newton,indent=2)+'\n')
        history.append(stats)
        print('THERMAL_STEP',json.dumps(stats),flush=True)
        (args.out/'history.json').write_text(json.dumps(history,indent=2)+'\n')
        np.savez_compressed(args.out/'latest_fields.npz',**o)
        dt=min(args.dt_us*1e-6,dt*1.25)
    np.savez_compressed(args.out/'fields_4us.npz',**o)
    np.savez_compressed(args.out/'thermal_domain_4us.npz',x_cm=thermal.x,y_cm=thermal.y,
                        triangles=thermal.triangles,temperature_K=thermal.T)
    with (args.out/'history.csv').open('w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(history[0]));w.writeheader();w.writerows(history)
    summary={'device':args.device,'pulse_duration_us':args.duration_us,
             'maximum_time_step_us':args.dt_us,'accepted_steps':len(history),
             'newton_relative_update_tolerance':1e-4,'newton_absolute_update_tolerance':1e6,
             'thermal_parameters':asdict(p),'final':history[-1],
             'electrical_model':'2-D Poisson + electron/hole Scharfetter-Gummel drift diffusion',
             'transient_model':'quasi-static electrical + transient heat, lagged conservative electrical power',
             'initial_condition':'cold fully on 400-V solution; gate switching transient not included',
             'cascode_LV_resistance_area_ohm_cm2':args.lv_resistance_area if args.device=='jfet' else None,
             'Si_MOSFET_model':'fixed 300-K resistor, no spatial LV die model' if args.device=='jfet' else None}
    (args.out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('device',choices=['mos','jfet']);p.add_argument('--checkpoint',type=Path)
    p.add_argument('--dt-us',type=float,default=.2);p.add_argument('--duration-us',type=float,default=4.)
    p.add_argument('--mesh-scale',type=float,default=2.5);p.add_argument('--thermal-depth',type=float,default=80.)
    p.add_argument('--lv-resistance-area',type=float,default=1e-4)
    p.add_argument('--out',type=Path,required=True)
    run(p.parse_args())

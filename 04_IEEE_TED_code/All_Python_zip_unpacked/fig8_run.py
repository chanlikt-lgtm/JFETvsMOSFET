"""Run the 400 V, 4 microsecond electrothermal Figure 8 reconstruction."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import spsolve

from fig8_solver import Device, T0, SOURCE, bias, edges, log_bernoulli


class HeatGrid:
    def __init__(self, device):
        self.material = device.mat
        self.xe = device.xe
        bot = device.ye[-1]
        self.ye = np.r_[device.ye, edges([(bot,20.,.60),(20.,45.,1.25),
                               (45.,80.,2.5),(80.,device.thermal_depth,4.)],1.)[1:]]
        self.y = (self.ye[:-1] + self.ye[1:])/2
        dy = np.diff(self.ye)
        dx = np.diff(self.xe)
        self.width = self.xe[-1]
        count = len(dy)*len(dx)
        self.electrical_count = device.count
        lattice = np.arange(count).reshape(len(dy),len(dx))
        i_x, j_x = lattice[:,:-1].ravel(), lattice[:,1:].ravel()
        i_y, j_y = lattice[:-1,:].ravel(), lattice[1:,:].ravel()
        self.i, self.j = np.r_[i_x,i_y], np.r_[j_x,j_y]
        self.cellarea = (dy[:,None]*dx[None,:]).ravel()
        self.area = np.r_[np.repeat(dy,len(dx)-1),np.tile(dx,len(dy)-1)]
        self.di = np.r_[np.tile(dx[:-1]/2,len(dy)),np.repeat(dy[:-1]/2,len(dx))]
        self.dj = np.r_[np.tile(dx[1:]/2,len(dy)),np.repeat(dy[1:]/2,len(dx))]
        self.back = lattice[-1]
        self.backdist = dy[-1]/2
        self.backarea = dx
        self.diag = np.arange(count)
        self.initial = np.full(count,T0)

    def advance(self, old, power, dt):
        """Implicit conduction at the new time with the old electrical source."""
        temperature = old.copy()
        source = np.zeros_like(old)
        source[:self.electrical_count] = power.ravel()
        mat = self.material
        h0 = mat.enthalpy(old)
        rhs_power = source*self.cellarea*1e-8
        for _ in range(24):
            k = mat.conductivity(temperature)
            coeff = self.area/(self.di/k[self.i]+self.dj/k[self.j])
            kb = self.backarea/(self.backdist/2/k[self.back] + self.backdist/2/mat.conductivity(T0))
            delta = temperature-old
            capacity = np.divide(mat.enthalpy(temperature)-h0, delta,
                                 out=mat.capacity(old), where=np.abs(delta)>1e-6)
            storage = capacity*self.cellarea*1e-8/dt
            diagonal = (np.bincount(self.i,weights=coeff,minlength=len(old))
                        + np.bincount(self.j,weights=coeff,minlength=len(old))
                        + storage)
            diagonal[self.back] += kb
            rhs = storage*old + rhs_power
            rhs[self.back] += kb*T0
            matrix = sp.coo_matrix((np.r_[diagonal,-coeff,-coeff],
                        (np.r_[self.diag,self.i,self.j],np.r_[self.diag,self.j,self.i])),
                        shape=(len(old),len(old))).tocsc()
            solution = spsolve(matrix,rhs)
            if np.max(abs(solution-temperature)) < 1e-7:
                break
            temperature = solution
        else:
            raise RuntimeError("Thermal Picard iteration did not converge")
        stored = np.dot(mat.enthalpy(solution)-h0,self.cellarea)*1e-4/self.width
        back = np.dot(kb,solution[self.back]-T0)*1e4/self.width*dt
        supplied = np.dot(source,self.cellarea)*1e-4/self.width*dt
        return solution, (stored,back,supplied)


def cascode(hv, low, temps, vstart, settings, root_tol=1e-7):
    """Solve the floating node at fixed lattice temperature on both dies."""
    th, tl = temps
    vs = vstart
    hstate, lstate, area = settings
    prior_v = None
    prior_error = None
    for _ in range(14):
        bh, bl = bias(vs=vs,vd=400), bias(vd=vs,vg=20)
        try:
            rh = hv.result(bh,th,hstate)
        except RuntimeError:
            if prior_v is None:
                raise
            hstate = hv.follow(bias(vs=prior_v,vd=400),bh,th,hstate)
            rh = hv.result(bh,th,hstate)
        try:
            rl = low.result(bl,tl,lstate)
        except RuntimeError:
            if prior_v is None:
                raise
            lstate = low.follow(bias(vd=prior_v,vg=20),bl,tl,lstate)
            rl = low.result(bl,tl,lstate)
        hstate, lstate = rh['state'], rl['state']
        hv_source = rh['terminal_out'][SOURCE]
        error = area*rl['jdrain'] - hv_source
        if abs(error) <= root_tol*max(1.,abs(hv_source)):
            return vs, rh, rl, error
        if prior_v is None:
            slope = area*max(1e3,rl['jdrain']/max(vs,1e-6))
        else:
            slope = (prior_error-error)/(prior_v-vs)
        prior_v, prior_error = vs, error
        vbound = max(.01,.5*vs)
        vs = max(.0001, vs + np.clip(-error/max(slope,1000),-vbound,1.2))
    raise RuntimeError(f'Cascode node failed to converge, Vx={vs:.5g}, mismatch={error:.4g} A/cm2')


def self_checks(devices):
    """Verify upwind limits, equilibrium, and the Newton linearization."""
    a = np.array([-1000.,-40.,-.01,0,.01,40.,1000.])
    log_b, _ = log_bernoulli(a)
    log_identity = np.max(abs(log_bernoulli(-a)[0]-log_b-a))
    assert log_identity < 1e-11
    uniform = np.exp(log_bernoulli(-a)[0]) - np.exp(log_b)
    drift_error = np.max(abs(uniform-a))/np.max(abs(a))
    assert drift_error < 2e-13
    validation = {'bernoulli_symmetry_abs_log': float(log_identity),
                  'uniform_carrier_drift_rel_error': float(drift_error)}
    rng = np.random.default_rng(114271)
    for kind, device in devices.items():
        state = device.equilibrium()
        temperature = np.full(device.count,T0)
        b = bias()
        data = device.setup(b,temperature)
        r,jac = device.assemble(state,data,True)
        result = device.evaluate(state,b,temperature,np.max(abs(r)))
        direction = rng.standard_normal(len(state))
        h = 1e-8
        fd = (device.assemble(state+h*direction,data)-
              device.assemble(state-h*direction,data))/(2*h)
        analytic = jac @ direction
        err = np.max(np.abs(fd-analytic))/np.max(np.abs(analytic))
        assert err < 2e-7 and np.max(abs(r)) < 2e-9
        out = np.max(np.abs(result['terminal_out']))
        validation[kind+'_equilibrium_max_terminal_j_Acm2'] = float(out)
        validation[kind+'_jacobian_directional_rel_inf_error'] = float(err)
    return validation


def save_grid(folder, device, heatgrid, latest, thermal_state, b):
    result = latest.copy()
    psi, ln, lp = np.split(result['state'],3)
    np.savez_compressed(folder / f'{device.kind}_fields.npz', x=device.x,y=device.y,
            xe=device.xe,ye=device.ye,labels=device.labels,doping_cm3=device.doping.reshape(device.ny,device.nx),
            thermal_y=heatgrid.y,thermal_ye=heatgrid.ye,
            temperature_K=thermal_state.reshape(-1,device.nx),
            contact_bias_V=b, **result)
    with (folder / f'{device.kind}_field_4us.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['x_um','depth_um','region_id','C_cm-3','psi_V','ln_n_over_1e16','ln_p_over_1e16',
                         'T_K','Jx_Acm-2','Jy_Acm-2','Jmag_Acm-2','Ex_Vcm-1','Ey_Vcm-1','Q_Wcm-3'])
        writer.writerows(zip(device.X.ravel(),device.Y.ravel(),device.labels.ravel(),device.doping,
                             psi,ln,lp,thermal_state[:device.count],result['Jx'].ravel(),result['Jy'].ravel(),
                             result['Jabs'].ravel(),result['Ex'].ravel(),result['Ey'].ravel(),result['heat'].ravel()))


def run(folder, refine, step_us, area_ratio, channel_doping, surface_mobility_scale,
        verbose=False):
    folder.mkdir(parents=True,exist_ok=True)
    devices = {kind: Device(kind,refine,channel_doping,surface_mobility_scale) for kind in ('mos','jfet','lv')}
    heats = {kind: HeatGrid(device) for kind,device in devices.items()}
    T = {kind: heat.initial for kind,heat in heats.items()}
    Tdev = {kind: T[kind][:device.count] for kind,device in devices.items()}
    flags = self_checks(devices)
    bm, bh, bl = bias(vd=400,vg=20), bias(vs=.5,vd=400), bias(vd=.5,vg=20)
    print('Initializing electrical branches', flush=True)
    mos, hv, low = (devices[kind] for kind in ('mos','jfet','lv'))
    wm = mos.turn_on(bm,Tdev['mos'],verbose)
    wh = hv.turn_on(bh,Tdev['jfet'],verbose)
    wl = low.turn_on(bl,Tdev['lv'],verbose)
    vx = .5
    cumulative = {kind: np.zeros(3) for kind in devices}
    rows = []
    nsteps = round(4 / step_us)
    time_us = np.linspace(0,4,nsteps+1)
    dt = 4/nsteps*1e-6
    old_temperature = None
    for step,t in enumerate(time_us):
        Tdev = {kind: T[kind][:device.count] for kind,device in devices.items()}
        if old_temperature is not None:
            wm = mos.follow_temperature(bm,old_temperature['mos'],Tdev['mos'],wm)
            wh = hv.follow_temperature(bias(vs=vx,vd=400),old_temperature['jfet'],Tdev['jfet'],wh)
            wl = low.follow_temperature(bias(vd=vx,vg=20),old_temperature['lv'],Tdev['lv'],wl)
        m = mos.result(bm,Tdev['mos'],wm)
        vx,h,l,balance = cascode(hv,low,(Tdev['jfet'],Tdev['lv']),vx,(wh,wl,area_ratio))
        old_temperature = Tdev
        results = {'mos':m, 'jfet':h, 'lv':l}
        wm,wh,wl = (result['state'] for result in (m,h,l))
        row = {'t_us': t, 'Vx_V':vx, 'cascode_node_balance_Acm2':balance}
        for kind,result in results.items():
            for var in ('jdrain','power_areal','power_face_integral','residual',
                        'current_balance','max_row_imbalance'):
                row[f'{kind}_{var}'] = result[var]
            row[f'{kind}_thermal_peak_K'] = np.max(T[kind])
            for en,value in zip(('stored','removed','input'),cumulative[kind]):
                row[f'{kind}_{en}_energy_Jcm2'] = value
        rows.append(row)
        print(f"{t:5.2f} us  Jd {m['jdrain']:7.0f} / {h['jdrain']:7.0f} A/cm2"
              f"  Tmax {max(T['mos']):6.0f} / {max(T['jfet']):6.0f} K"
              f"  Vx {vx:7.4f} V", flush=True)
        if step == nsteps:
            break
        for kind, heat in heats.items():
            T[kind], energy = heat.advance(T[kind],results[kind]['heat'],dt)
            cumulative[kind] += energy
    for kind, b in [('mos',bm),('jfet',bias(vs=vx,vd=400)),('lv',bias(vd=vx,vg=20))]:
        save_grid(folder,devices[kind],heats[kind],results[kind],T[kind],b)
        result=results[kind]
        en = cumulative[kind]
        flags[kind+'_thermal_relative_energy_imbalance'] = float(abs(en[0]+en[1]-en[2])/en[2])
        flags[kind+'_max_time_residual'] = float(max(row[f'{kind}_residual'] for row in rows))
        flags[kind+'_max_time_terminal_relative_imbalance'] = float(max(row[f'{kind}_current_balance'] for row in rows))
        flags[kind+'_final_relative_JE_work_mismatch'] = float(
            abs(result['power_areal']-result['power_face_integral'])/abs(result['power_face_integral']))
        flags[kind+'_grid_nx_ny'] = (devices[kind].nx,devices[kind].ny)
        assert flags[kind+'_thermal_relative_energy_imbalance'] < 2e-6
        assert flags[kind+'_max_time_terminal_relative_imbalance'] < 2e-6
        assert flags[kind+'_final_relative_JE_work_mismatch'] < 2e-6
    flags.update({'refinement':refine,'step_us':dt*1e6,'area_ratio':area_ratio,
                  'channel_doping_cm-3':channel_doping,'surface_mobility_scale':surface_mobility_scale})
    (folder/'validation.json').write_text(json.dumps(flags,indent=2)+'\n')
    with (folder/'transient.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refine',type=float,default=1.)
    parser.add_argument('--step-us',type=float,default=.2)
    parser.add_argument('--area-ratio',type=float,default=1.)
    parser.add_argument('--channel-doping',type=float,default=3.5e16)
    parser.add_argument('--surface-mobility-scale',type=float,default=1.)
    parser.add_argument('--verbose',action='store_true')
    parser.add_argument('--output',type=Path,default=Path('run'))
    arg=parser.parse_args()
    if min(arg.refine,arg.step_us,arg.area_ratio,arg.channel_doping,arg.surface_mobility_scale)<=0 or arg.step_us>4:
        parser.error('Use positive parameters and a time step no greater than 4 microseconds.')
    run(arg.output,arg.refine,arg.step_us,arg.area_ratio,arg.channel_doping,arg.surface_mobility_scale,arg.verbose)


if __name__ == '__main__':
    main()

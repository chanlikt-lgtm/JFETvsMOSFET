"""Explicitly assumed 2-D SiC JFET Poisson/drift-diffusion reconstruction.

This is not a reconstruction of an unpublished Silvaco input deck. The paper
specifies source/drain/gate and drift dopings and channel/drift lengths; it
does not specify neck width, neck doping, profiles, or a calibrated transport
model. Geometry and all such closures are explicit below. Units are cm, V,
K, A/cm2; contact currents are A per cm of out-of-plane depth.
"""
from __future__ import annotations
import json
import os
from dataclasses import dataclass,asdict
from pathlib import Path
import sys
import numpy as np

os.environ.setdefault('DEVSIM_MATH_LIBS','/usr/lib/x86_64-linux-gnu/liblapack.so.3:/usr/lib/x86_64-linux-gnu/libblas.so.3')
for candidate in [Path(__file__).parent/'vendor',Path(__file__).parent.parent/'work_new_source/vendor']:
    if candidate.exists():
        sys.path.insert(0,str(candidate))
        break
import devsim as ds
for precision in ['extended_solver','extended_model','extended_equation']:
    ds.set_parameter(name=precision,value=True)
from devsim.python_packages.model_create import CreateSolution,CreateEdgeModel,CreateEdgeModelDerivatives
from temperature_physics import (CreateSiliconPotentialOnly,
    CreateSiliconPotentialOnlyContact,CreateSiliconDriftDiffusion,
    CreateSiliconDriftDiffusionAtContact)


@dataclass
class JFETParameters:
    width_um:float=3.2
    gap_um:float=1.2
    gate_depth_um:float=4.0
    gate_contact_inset_um:float=.01
    channel_length_um:float=1.2
    drift_length_um:float=10.0
    drain_contact_depth_um:float=.3
    neck_doping_cm3:float=1e17
    drift_doping_cm3:float=1.5e15
    source_drain_doping_cm3:float=1e19
    gate_doping_cm3:float=1e19
    relative_permittivity:float=9.7
    electron_vsat_300_cm_s:float=1.2e7
    hole_vsat_300_cm_s:float=1e7
    electron_mobility_exponent:float=2.8
    hole_mobility_300_cm2_V_s:float=100.0
    srh_lifetime_s:float=1e-6
    starting_temperature_K:float=300.0


class JFET2D:
    def __init__(self,name='jfet',refinement=1.0,parameters=None):
        self.name=name;self.region='SiC';self.p=parameters or JFETParameters()
        self.refinement=float(refinement);self.bias=dict(drain=0.0,source=0.0,gate_left=0.0,gate_right=0.0)
        self.continuation=[]
        self.setup()

    def node(self,name):
        return np.asarray(ds.get_node_model_values(device=self.name,region=self.region,name=name))

    def setup(self):
        d,r,p=self.name,self.region,self.p
        mesh=d+'_mesh';u=1e-4
        width=p.width_um*u;gap=p.gap_um*u;left=(width-gap)/2;right=(width+gap)/2
        yg=p.gate_depth_um*u;ys=yg-p.channel_length_um*u
        yd=yg+p.drift_length_um*u;bottom=yd+p.drain_contact_depth_um*u
        ds.create_2d_mesh(mesh=mesh)
        for axis,limit in [('x',width),('y',bottom)]:
            ds.add_2d_mesh_line(mesh=mesh,dir=axis,pos=-1e-8,ps=1e-8)
            ds.add_2d_mesh_line(mesh=mesh,dir=axis,pos=limit+1e-8,ps=1e-8)
        # Coarse drift, fine gate-neck and source transition. Refinement scales all spacing.
        for pos,spacing in [(0,.18),(left-.15*u,.05),(left,.025),
                            ((left+right)/2,.08),(right,.025),(right+.15*u,.05),(width,.18)]:
            ds.add_2d_mesh_line(mesh=mesh,dir='x',pos=pos,ps=spacing*u/self.refinement)
        for pos,spacing in [(0,.15),(ys-.15*u,.06),(ys,.025),(ys+.15*u,.05),
                            (yg-.15*u,.05),(yg,.025),(yg+.2*u,.08),
                            ((yg+yd)/2,.45),(yd,.08),(bottom,.08)]:
            ds.add_2d_mesh_line(mesh=mesh,dir='y',pos=pos,ps=spacing*u/self.refinement)
        ds.add_2d_region(mesh=mesh,region='air',material='Air')
        ds.add_2d_region(mesh=mesh,region=r,material='4H-SiC',xl=0,xh=width,yl=0,yh=bottom)
        ds.add_2d_contact(mesh=mesh,name='source',region=r,material='metal',yl=0,yh=0,xl=left,xh=right)
        ds.add_2d_contact(mesh=mesh,name='drain',region=r,material='metal',yl=bottom,yh=bottom)
        # Gate metal ends inside the p+ block, 10 nm before the p/n interface.
        # Including the junction node would create an unintended n contact.
        ds.add_2d_contact(mesh=mesh,name='gate_left',region=r,material='metal',xl=0,xh=0,yl=0,yh=yg-p.gate_contact_inset_um*u)
        ds.add_2d_contact(mesh=mesh,name='gate_right',region=r,material='metal',xl=width,xh=width,yl=0,yh=yg-p.gate_contact_inset_um*u)
        ds.finalize_mesh(mesh=mesh);ds.create_device(mesh=mesh,device=d)
        x=self.node('x');y=self.node('y')
        neck=y<yg;gate=((x<=left)|(x>=right))&(y<yg)
        source=(x>left)&(x<right)&(y<=ys)
        doping=np.full(len(x),p.drift_doping_cm3)
        doping[neck]=p.neck_doping_cm3;doping[gate]=-p.gate_doping_cm3
        doping[source]=p.source_drain_doping_cm3;doping[y>=yd]=p.source_drain_doping_cm3
        # Contact endpoints are assigned their own reservoir type, avoiding p-contact nodes at source corners.
        doping[(y==0)&(x>=left)&(x<=right)]=p.source_drain_doping_cm3
        ds.node_solution(device=d,region=r,name='NetDoping')
        ds.set_node_values(device=d,region=r,name='NetDoping',values=doping.tolist())
        ds.node_solution(device=d,region=r,name='Temperature')
        ds.set_node_values(device=d,region=r,name='Temperature',values=np.full(len(x),p.starting_temperature_K).tolist())
        for name,value in {'Permittivity':p.relative_permittivity*8.8541878128e-14,
                           'ElectronCharge':1.602176634e-19,'Boltzmann':1.380649e-23,
                           'taun':p.srh_lifetime_s,'taup':p.srh_lifetime_s}.items():
            ds.set_parameter(device=d,region=r,name=name,value=value)
        for name,expr in [('ThermalVoltage','Boltzmann*Temperature/ElectronCharge'),
                          ('Nc','1.8e19*(Temperature/300)^1.5'),
                          ('Nv','2.1e19*(Temperature/300)^1.5'),
                          ('Eg','3.265-6.5e-4*Temperature^2/(Temperature+1300)'),
                          ('n_i','(Nc*Nv)^0.5*exp(-Eg/(2*ThermalVoltage))'),('n1','n_i'),('p1','n_i'),
                          ('mu_n_low',f'1141*(Temperature/300)^(-{p.electron_mobility_exponent})/(1+(abs(NetDoping)/1.94e17)^0.61)'),
                          ('mu_p_low',f'{p.hole_mobility_300_cm2_V_s}*(Temperature/300)^(-2.2)'),
                          ('vsat_n',f'{p.electron_vsat_300_cm_s}*(Temperature/300)^(-0.44)'),
                          ('vsat_p',f'{p.hole_vsat_300_cm_s}*(Temperature/300)^(-0.44)')]:
            ds.node_model(device=d,region=r,name=name,equation=expr)
        for name in ['ThermalVoltage','mu_n_low','mu_p_low','vsat_n','vsat_p']:
            edge='V_t' if name=='ThermalVoltage' else name+'_edge'
            ds.edge_average_model(device=d,region=r,node_model=name,edge_model=edge,average_type='geometric')
        CreateSolution(d,r,'Potential')
        CreateSiliconPotentialOnly(d,r)
        for c in self.bias:
            ds.set_parameter(device=d,name=c+'_bias',value=0.0)
            CreateSiliconPotentialOnlyContact(d,r,c)
        # Neutral initial potential dramatically improves wide-bandgap equilibrium convergence.
        ni=self.node('n_i');vt=self.node('ThermalVoltage')
        initial=np.sign(doping)*vt*np.log(np.maximum(np.abs(doping),1)/ni)
        ds.set_node_values(device=d,region=r,name='Potential',values=initial.tolist())
        ds.solve(type='dc',absolute_error=1e-11,relative_error=1e-10,maximum_iterations=100)
        CreateSolution(d,r,'Electrons');CreateSolution(d,r,'Holes')
        ds.set_node_values(device=d,region=r,name='Electrons',init_from='IntrinsicElectrons')
        ds.set_node_values(device=d,region=r,name='Holes',init_from='IntrinsicHoles')
        for name,expr in [('mu_n','mu_n_low_edge/(1+(mu_n_low_edge*ElectricField/vsat_n_edge)^2)^0.5'),
                          ('mu_p','mu_p_low_edge/(1+(mu_p_low_edge*ElectricField/vsat_p_edge)^2)^0.5')]:
            CreateEdgeModel(d,r,name,expr)
            CreateEdgeModelDerivatives(d,r,name,expr,'Potential')
        CreateSiliconDriftDiffusion(d,r,'mu_n','mu_p')
        for c in self.bias:CreateSiliconDriftDiffusionAtContact(d,r,c)
        self._solve()
        for carrier,sign in [('Electrons','-'),('Holes','+')]:
            qfn='QuasiFermi'+carrier
            ds.node_model(device=d,region=r,name=qfn,equation=f'Potential {sign} ThermalVoltage*log(max({carrier},1e-300)/n_i)')
            ds.edge_average_model(device=d,region=r,node_model=qfn,edge_model=qfn+'Field',average_type='negative_gradient')
        for model in ['ElectricField','ElectronCurrent','HoleCurrent','QuasiFermiElectronsField','QuasiFermiHolesField']:
            ds.element_from_edge_model(device=d,region=r,edge_model=model)
        ds.element_model(device=d,region=r,name='DiscreteJoulePower',
            equation='(ElectronCurrent+HoleCurrent)*ElectricField*ElementEdgeCouple/EdgeInverseLength')
        ds.element_model(device=d,region=r,name='DiscreteDissipativePower',
            equation='(ElectronCurrent*QuasiFermiElectronsField+HoleCurrent*QuasiFermiHolesField)*ElementEdgeCouple/EdgeInverseLength')

    def _solve(self):
        return ds.solve(type='dc',absolute_error=1e12,relative_error=1e-5,
                        maximum_iterations=70,maximum_divergence=15,info=True)

    def _snapshot(self):
        return {v:self.node(v).tolist() for v in ['Potential','Electrons','Holes']}

    def _restore(self,s):
        for v,a in s.items():ds.set_node_values(device=self.name,region=self.region,name=v,values=a)

    def solve_bias(self,vd=400.0,vs=0.0,vg=0.0,max_step=20.0):
        target=dict(drain=float(vd),source=float(vs),gate_left=float(vg),gate_right=float(vg))
        # Ramp each terminal separately and restore complete solution after failed continuation steps.
        for contact in ['source','gate_left','gate_right','drain']:
            current=self.bias[contact];end=target[contact]
            step=min(abs(end-current),(.1 if abs(current)<1 else max_step) if contact=='drain' else .2)
            while abs(end-current)>1e-10:
                trial=current+np.sign(end-current)*min(step,abs(end-current))
                saved=self._snapshot()
                if contact=='drain':
                    # Extend the imposed contact-voltage increment through the
                    # drift as an initial guess; Newton still solves every PDE.
                    y=self.node('y');yg=self.p.gate_depth_um*1e-4
                    weight=np.clip((y-yg)/(y.max()-yg),0,1)
                    guess=np.asarray(saved['Potential'])+(trial-current)*weight
                    ds.set_node_values(device=self.name,region=self.region,name='Potential',values=guess.tolist())
                ds.set_parameter(device=self.name,name=contact+'_bias',value=float(trial))
                try:
                    self._solve()
                except ds.error:
                    self._restore(saved)
                    ds.set_parameter(device=self.name,name=contact+'_bias',value=float(current))
                    step*=.5
                    if step<1e-5:raise RuntimeError(f'Bias continuation failed at {contact}={current}')
                    continue
                current=float(trial);self.bias[contact]=current
                self.continuation.append(dict(contact=contact,bias_V=current,step_V=step))
                print(f'BIAS {contact}={current:.8g} V',flush=True)
                if contact=='drain' and getattr(self,'checkpoint_path',None):
                    self.export(self.checkpoint_path)
                step=min(step*1.5,max_step if contact=='drain' else .2)
        return self.currents()

    @classmethod
    def from_checkpoint(cls,path,name='jfet'):
        """Rebuild the same equations and restore a converged nodal checkpoint.

        This performs the equilibrium initialization but skips the expensive
        high-voltage continuation. No hidden native solver state is required.
        """
        path=Path(path);metadata=json.loads(path.with_suffix('.json').read_text())
        model=cls(name=name,refinement=metadata.get('refinement',1.0),
                  parameters=JFETParameters(**metadata['parameters']))
        data=np.load(path)
        if not (np.array_equal(model.node('x'),data['x_cm']) and np.array_equal(model.node('y'),data['y_cm'])):
            raise ValueError('Checkpoint mesh differs from rebuilt mesh')
        for field,key in [('Potential','psi_V'),('Electrons','n_cm3'),('Holes','p_cm3'),('Temperature','temperature_K')]:
            ds.set_node_values(device=name,region=model.region,name=field,values=data[key].tolist())
        model.bias=metadata['bias']
        for c,v in model.bias.items():ds.set_parameter(device=name,name=c+'_bias',value=v)
        if not np.array_equal(model.node('NetDoping'),data['net_doping_cm3']):
            raise ValueError('Checkpoint doping profile differs from the rebuilt model')
        model._solve()
        return model

    def set_temperature(self,temperature,solve=True):
        a=np.asarray(temperature,dtype=float)
        if a.ndim==0:a=np.full(len(self.node('x')),float(a))
        if a.shape!=self.node('x').shape or np.any(a<100):raise ValueError('Invalid temperature array')
        previous=self.node('Temperature');previous_solution=self._snapshot()
        ds.set_node_values(device=self.name,region=self.region,name='Temperature',values=a.tolist())
        if solve:
            try:self._solve()
            except ds.error:
                self._restore(previous_solution)
                ds.set_node_values(device=self.name,region=self.region,name='Temperature',values=previous.tolist())
                raise
        return self.currents()

    def currents(self):
        return {c:sum(ds.get_contact_current(device=self.name,contact=c,equation=e)
                       for e in ['ElectronContinuityEquation','HoleContinuityEquation']) for c in self.bias}

    def export(self,path=None):
        d,r=self.name,self.region
        out={name:self.node(model) for name,model in [('x_cm','x'),('y_cm','y'),('psi_V','Potential'),
             ('n_cm3','Electrons'),('p_cm3','Holes'),('temperature_K','Temperature'),
             ('net_doping_cm3','NetDoping'),('Un_V','QuasiFermiElectrons'),('Up_V','QuasiFermiHoles')]}
        triangles=np.asarray(ds.get_element_node_list(device=d,region=r,reorder=True),dtype=int)
        out['triangles']=triangles
        for key,model in [('E','ElectricField'),('Jn','ElectronCurrent'),('Jp','HoleCurrent'),
                          ('Fn','QuasiFermiElectronsField'),('Fp','QuasiFermiHolesField')]:
            for axis in ['x','y']:
                v=np.asarray(ds.get_element_model_values(device=d,region=r,name=model+'_'+axis))
                out[key+axis]=v.reshape(-1,3).mean(axis=1)
        out['Jx']=out['Jnx']+out['Jpx'];out['Jy']=out['Jny']+out['Jpy']
        out['J_A_cm2']=np.hypot(out['Jx'],out['Jy'])
        out['Qjoule_W_cm3']=out['Jx']*out['Ex']+out['Jy']*out['Ey']
        out['Qdiss_W_cm3']=out['Jnx']*out['Fnx']+out['Jny']*out['Fny']+out['Jpx']*out['Fpx']+out['Jpy']*out['Fpy']
        xy=np.column_stack([out['x_cm'],out['y_cm']])[triangles]
        a=xy[:,1]-xy[:,0];b=xy[:,2]-xy[:,0]
        out['element_area_cm2']=.5*np.abs(a[:,0]*b[:,1]-a[:,1]*b[:,0])
        edge_power=np.asarray(ds.get_element_model_values(device=d,region=r,name='DiscreteJoulePower')).reshape(-1,3).sum(axis=1)
        dissipative_power=np.asarray(ds.get_element_model_values(device=d,region=r,name='DiscreteDissipativePower')).reshape(-1,3).sum(axis=1)
        out['heat_W_cm3']=edge_power/out['element_area_cm2']
        out['dissipative_heat_W_cm3']=dissipative_power/out['element_area_cm2']
        out['element_x_cm']=xy[:,:,0].mean(axis=1);out['element_y_cm']=xy[:,:,1].mean(axis=1)
        currents=self.currents()
        self.last_metrics=dict(currents_A_cm=currents,current_balance_A_cm=sum(currents.values()),
           electrical_terminal_power_W_cm=sum(currents[c]*self.bias[c] for c in currents),
           integrated_JdotE_W_cm=float(np.dot(out['element_area_cm2'],out['Qjoule_W_cm3'])),
           integrated_dissipation_W_cm=float(np.dot(out['element_area_cm2'],out['Qdiss_W_cm3'])),
           integrated_conservative_heat_W_cm=float(edge_power.sum()),
           integrated_conservative_dissipation_W_cm=float(dissipative_power.sum()),
           negative_conservative_heat_W_cm=float(edge_power[edge_power<0].sum()),
           max_current_density_A_cm2=float(out['J_A_cm2'].max()),
           max_temperature_K=float(out['temperature_K'].max()),nodes=len(out['x_cm']),triangles=len(triangles),
           bias=self.bias,parameters=asdict(self.p),refinement=self.refinement)
        if path:
            path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(path,**out)
            path.with_suffix('.json').write_text(json.dumps(self.last_metrics,indent=2)+'\n')
        return out


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--vd',type=float,default=400)
    parser.add_argument('--vs',type=float,default=0)
    parser.add_argument('--temperature',type=float,default=300)
    parser.add_argument('--refinement',type=float,default=1)
    parser.add_argument('--out',type=Path,default=Path(__file__).parent/'results/jfet_300K.npz')
    args=parser.parse_args()
    model=JFET2D(refinement=args.refinement)
    model.solve_bias(vd=args.vd,vs=args.vs)
    for t in np.arange(310,args.temperature+1e-9,10):model.set_temperature(t)
    model.export(args.out)
    print('RESULT '+json.dumps(model.last_metrics))

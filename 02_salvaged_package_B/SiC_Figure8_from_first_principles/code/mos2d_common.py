#!/usr/bin/env python3
"""2-D planar SiC MOSFET, common-SiC-material version 1.

Poisson + Scharfetter-Gummel drift diffusion. Bulk electron/hole transport,
high-field exponent, and geometric edge averages match the JFET example.
The explicit surface-channel mobility remains a MOS interface assumption.

An independently specified example for Fig.8 of Wu et al (2021), not its
unpublished SILVACO deck. Units cm,V,K,A. Region dimensions not in Table1
are assumptions. Full ionization, classical densities, empirical mobilities,
SRH, no impact ionization or tunnelling. Carrier-temperature=local lattice T;
nonisothermal thermodiffusion/band-edge terms omitted.
"""
from pathlib import Path
import os,sys,json,math
import numpy as np
VENDOR=Path(__file__).resolve().parents[1]/'work_new_source'/'vendor'
if VENDOR.exists():sys.path.insert(0,str(VENDOR))
if Path('/usr/lib/x86_64-linux-gnu/liblapack.so.3').exists():
 os.environ.setdefault('DEVSIM_MATH_LIBS','/usr/lib/x86_64-linux-gnu/liblapack.so.3:/usr/lib/x86_64-linux-gnu/libblas.so.3')
import devsim as ds
from devsim.python_packages.model_create import (CreateSolution,CreateNodeModel,CreateNodeModelDerivative,
 CreateEdgeModel,CreateEdgeModelDerivatives,CreateContactNodeModel)
from devsim.python_packages.simple_physics import (CreateOxidePotentialOnly,CreateSiliconOxideInterface,
 CreatePE,CreateSRH,CreateECE,CreateHCE)
from devsim.python_packages.simple_dd import CreateBernoulli
Q=1.602176634e-19;KB=1.380649e-23/Q;EPS0=8.8541878128e-14
MODEL_VERSION='sic-common-v1'
MATERIAL_PARAMETERS={'electron_bulk_mu300':1141.,'electron_bulk_temperature_exponent':2.8,'electron_bulk_Nref_cm3':1.94e17,'electron_bulk_doping_exponent':.61,'electron_vsat300_cm_s':1.2e7,'hole_mu300':100.,'hole_temperature_exponent':2.2,'hole_vsat300_cm_s':1e7,'velocity_temperature_exponent':.44,'high_field_beta':2.,'edge_average':'geometric','mos_surface_mu300':50.,'mos_surface_temperature_exponent':1.5}

class MOS2D:
 def __init__(self,name='sic_mos_common',mesh_scale=1.,extended=True,initial_gate=20.):
  self.mesh_scale=mesh_scale;self.extended=extended
  self.device=name;self.region='sic';self.vg=0.;self.vd=0.;self.T=300.;self.gate_offset=0.
  if name in ds.get_device_list():ds.delete_device(device=name)
  if extended and ds.get_parameter(name='info').get('extended_precision'):
   ds.set_parameter(name='extended_model',value=True)
   ds.set_parameter(name='extended_equation',value=True)
   ds.set_parameter(name='extended_solver',value=(extended is True))
  mesh=name+'_mesh';ds.create_2d_mesh(mesh=mesh)
  # Coordinates in micrometres; ps/ns are mesh spacing to either side.
  xlines=[(-.1,.1),(0,.15),(.3,.03),(2.65,.025),(2.7,.015),(2.8,.01),(3.,.01),(3.2,.04),(5.,.18),(5.1,.1)]
  ylines=[(-.1,.02),(-.05,.01),(0.,.0005),(.005,.001),(.02,.003),(.2,.015),(.25,.02),(.95,.025),(1.,.015),(1.1,.03),(2.,.12),(7.8,.25),(8.,.025),(8.2,.025),(8.3,.05)]
  for a,h in xlines:ds.add_2d_mesh_line(mesh=mesh,dir='x',pos=a*1e-4,ps=h*mesh_scale*1e-4)
  for a,h in ylines:ds.add_2d_mesh_line(mesh=mesh,dir='y',pos=a*1e-4,ps=h*mesh_scale*1e-4)
  ds.add_2d_region(mesh=mesh,region='air',material='Air')
  ds.add_2d_region(mesh=mesh,region='sic',material='SiC',xl=0,xh=5e-4,yl=0,yh=8.2e-4)
  ds.add_2d_region(mesh=mesh,region='oxide',material='Oxide',xl=2.7e-4,xh=5e-4,yl=-.05e-4,yh=0)
  ds.add_2d_contact(mesh=mesh,name='source',region='sic',material='metal',bloat=1e-10,xl=.3e-4,xh=2.65e-4,yl=0,yh=0)
  ds.add_2d_contact(mesh=mesh,name='body',region='sic',material='metal',bloat=1e-10,xl=0,xh=.25e-4,yl=0,yh=0)
  ds.add_2d_contact(mesh=mesh,name='drain',region='sic',material='metal',bloat=1e-10,yl=8.2e-4,yh=8.2e-4)
  ds.add_2d_contact(mesh=mesh,name='gate',region='oxide',material='metal',bloat=1e-10,yl=-.05e-4,yh=-.05e-4)
  ds.add_2d_interface(mesh=mesh,name='sic_oxide',region0='sic',region1='oxide')
  ds.finalize_mesh(mesh=mesh);ds.create_device(mesh=mesh,device=name)
  d=name;r='sic'
  self.x=np.array(ds.get_node_model_values(device=d,region=r,name='x'))
  self.y=np.array(ds.get_node_model_values(device=d,region=r,name='y'))
  # Abrupt rectangular implants. Exact lateral implant profiles were not given.
  dop=np.full(self.x.size,1.5e15)
  body=(self.x<=3e-4)&(self.y<=1e-4)
  dop[body]=-2.5e17
  source=(self.x>=.3e-4)&(self.x<=2.8e-4)&(self.y<=.2e-4)
  dop[source]=1e19
  dop[self.y>=8e-4]=1e19
  for n,values in [('NetDoping',dop),('Temperature',np.full(len(dop),300.))]:
   ds.node_solution(device=d,region=r,name=n);ds.set_node_values(device=d,region=r,name=n,values=values.tolist())
  self.doping=dop
  print('MOS contacts',ds.get_contact_list(device=d),flush=True)
  for reg,ep in [('sic',9.7),('oxide',3.9)]:
   ds.set_parameter(device=d,region=reg,name='Permittivity',value=ep*EPS0)
   ds.set_parameter(device=d,region=reg,name='ElectronCharge',value=Q)
   CreateSolution(d,reg,'Potential')
  for n,v in [('gate_bias',0.),('source_bias',0.),('body_bias',0.),('drain_bias',0.),('gate_offset',0.),('highfield',0.)]:
   ds.set_parameter(device=d,name=n,value=v)
  self._temperature_models()
  ni=np.array(ds.get_node_model_values(device=d,region=r,name='n_i'))
  vt=np.array(ds.get_node_model_values(device=d,region=r,name='ThermalVoltage'))
  ds.set_node_values(device=d,region=r,name='Potential',values=(vt*np.arcsinh(dop/(2*ni))).tolist())
  # Equilibrium Poisson uses local Boltzmann density, then switch to n,p unknowns.
  for n,e in [('IntrinsicElectrons','n_i*exp(Potential/ThermalVoltage)'),('IntrinsicHoles','n_i*exp(-Potential/ThermalVoltage)'),
              ('PotentialIntrinsicCharge','-ElectronCharge*kahan3(IntrinsicHoles,-IntrinsicElectrons,NetDoping)')]:
   CreateNodeModel(d,r,n,e);CreateNodeModelDerivative(d,r,n,e,'Potential')
  for n,e in [('ElectricField','(Potential@n0-Potential@n1)*EdgeInverseLength'),('PotentialEdgeFlux','Permittivity*ElectricField')]:
   CreateEdgeModel(d,r,n,e);CreateEdgeModelDerivatives(d,r,n,e,'Potential')
  ds.equation(device=d,region=r,name='PotentialEquation',variable_name='Potential',node_model='PotentialIntrinsicCharge',edge_model='PotentialEdgeFlux',variable_update='log_damp')
  CreateOxidePotentialOnly(d,'oxide','default');CreateSiliconOxideInterface(d,'sic_oxide')
  for c in ['source','body','drain']:self._ohmic_contact(c,False)
  CreateContactNodeModel(d,'gate','gate_potential','Potential-gate_bias-gate_offset')
  CreateContactNodeModel(d,'gate','gate_potential:Potential','1')
  ds.contact_equation(device=d,contact='gate',name='PotentialEquation',node_model='gate_potential',edge_charge_model='PotentialEdgeFlux')
  self.set_temperature(300.,solve=False)
  print('MOS mesh nodes',len(self.x),'elements',len(ds.get_element_node_list(device=d,region=r)),flush=True)
  self._solve(equilibrium=True)
  # At Vd=0 a gate sweep remains equilibrium: solve one Poisson unknown per
  # node, then initialize the three-equation transport system exactly.
  for gate_value in np.linspace(0.,initial_gate,max(2,int(abs(initial_gate))+1))[1:]:
   ds.set_parameter(device=d,name='gate_bias',value=float(gate_value))
   self._solve(equilibrium=True);self.vg=float(gate_value)
   print('MOS equilibrium gate',self.vg,flush=True)
  for n,old in [('Electrons','IntrinsicElectrons'),('Holes','IntrinsicHoles')]:
   CreateSolution(d,r,n);ds.set_node_values(device=d,region=r,name=n,init_from=old)
  CreatePE(d,r)
  ds.equation(device=d,region=r,name='PotentialEquation',variable_name='Potential',node_model='PotentialNodeCharge',edge_model='PotentialEdgeFlux',variable_update='default')
  CreateBernoulli(d,r);CreateSRH(d,r)
  # Local edge high-field closure. The low-field mobility is the geometric mean, as in the JFET.
  for n,e in [('MuN','MuN0/(1+highfield*(MuN0*ElectricField/Vsat)^2)^0.5'),
              ('MuP','MuP0/(1+highfield*(MuP0*ElectricField/VsatP)^2)^0.5')]:
   CreateEdgeModel(d,r,n,e);CreateEdgeModelDerivatives(d,r,n,e,'Potential')
  CreateECE(d,r,'MuN');CreateHCE(d,r,'MuP')
  for c in ['source','body','drain']:self._ohmic_contact(c,True)
  self._solve()

 def _temperature_models(self):
  d=self.device;r=self.region
  for name,expr in [('ThermalVoltage','1.380649e-23*Temperature/ElectronCharge'),
   ('Nc','1.8e19*(Temperature/300)^1.5'),('Nv','2.1e19*(Temperature/300)^1.5'),
   ('Eg','3.265-6.5e-4*Temperature^2/(Temperature+1300)'),
   ('n_i','(Nc*Nv)^0.5*exp(-Eg/(2*ThermalVoltage))'),
   ('n1','n_i'),('p1','n_i'),('taun','1e-6'),('taup','1e-6'),
   ('Majority','0.5*(abs(NetDoping)+(NetDoping^2+4*n_i^2)^0.5)'),
   ('EqElectrons','ifelse(NetDoping>0,Majority,n_i^2/Majority)'),
   ('EqHoles','ifelse(NetDoping<0,Majority,n_i^2/Majority)'),
   ('MuNNode','ifelse((x>2.75e-4)&&(x<3.05e-4)&&(y<0.05e-4),50*(Temperature/300)^(-1.5),1141*(Temperature/300)^(-2.8)/(1+(abs(NetDoping)/1.94e17)^0.61))'),
   ('MuPNode','100*(Temperature/300)^(-2.2)'),
   ('VsatNode','1.2e7*(Temperature/300)^(-0.44)'),('VsatPNode','1e7*(Temperature/300)^(-0.44)')]:
   CreateNodeModel(d,r,name,expr)
  for n in ['Temperature','ThermalVoltage','MuNNode','MuPNode','VsatNode','VsatPNode']:
   ds.edge_from_node_model(device=d,region=r,node_model=n)
  # Edge quantities share names with node quantities intentionally.
  for n,e in [('V_t','(ThermalVoltage@n0*ThermalVoltage@n1)^0.5'),('MuN0','(MuNNode@n0*MuNNode@n1)^0.5'),('MuP0','(MuPNode@n0*MuPNode@n1)^0.5'),('Vsat','(VsatNode@n0*VsatNode@n1)^0.5'),('VsatP','(VsatPNode@n0*VsatPNode@n1)^0.5')]:
   CreateEdgeModel(d,r,n,e)

 def _ohmic_contact(self,c,dd):
  d=self.device
  n=c+'_potential';e='Potential-'+c+'_bias-ThermalVoltage*log(EqElectrons/n_i)'
  CreateContactNodeModel(d,c,n,e);CreateContactNodeModel(d,c,n+':Potential','1')
  ds.contact_equation(device=d,contact=c,name='PotentialEquation',node_model=n,edge_charge_model='PotentialEdgeFlux')
  if dd:
   for carrier,eq,current in [('Electrons','ElectronContinuityEquation','ElectronCurrent'),('Holes','HoleContinuityEquation','HoleCurrent')]:
    n=c+'_'+carrier
    CreateContactNodeModel(d,c,n,carrier+'-Eq'+carrier)
    CreateContactNodeModel(d,c,n+':'+carrier,'1')
    ds.contact_equation(device=d,contact=c,name=eq,node_model=n,edge_current_model=current)

 def _solve(self,equilibrium=False):
  if equilibrium:
   return ds.solve(type='dc',absolute_error=1e-6,relative_error=1e-8,maximum_iterations=80)
  info=ds.solve(type='dc',absolute_error=1e6,relative_error=1e-4,maximum_iterations=50,info=True)
  if not info.get('converged',False):raise RuntimeError('Electrical Newton iteration did not converge')
  self.last_newton=info['iterations'][-1]
  eqs=[e for d in self.last_newton['devices'] for r in d['regions'] for e in r['equations']]
  self.max_potential_update=max([e['absolute_error'] for e in eqs if e['name']=='PotentialEquation'] or [0.])
  self.max_carrier_update=max([e['absolute_error'] for e in eqs if e['name']!='PotentialEquation'] or [0.])
  if self.max_potential_update>1e-7:raise RuntimeError('Potential Newton update exceeded 1e-7 V')
  return info

 def set_temperature(self,T,solve=True):
  a=np.broadcast_to(np.asarray(T,dtype=float),self.x.shape).copy()
  ds.set_node_values(device=self.device,region=self.region,name='Temperature',values=a.tolist())
  self.T=float(np.mean(a))
  tgate=float(np.mean(a[self.y==0.]));vt=KB*tgate;eg=3.265-6.5e-4*tgate*tgate/(tgate+1300)
  # Intrinsic workfunction minus assumed 4.1-eV gate metal workfunction.
  self.gate_offset=3.7+eg/2+0.5*vt*math.log(1.8/2.1)-4.1
  ds.set_parameter(device=self.device,name='gate_offset',value=self.gate_offset)
  if solve:self._solve()

 def _snapshot(self):
  return {(r,n):ds.get_node_model_values(device=self.device,region=r,name=n) for r in ['sic','oxide'] for n in (['Potential','Electrons','Holes'] if r=='sic' else ['Potential'])}

 def _restore(self,s):
  for (r,n),a in s.items():ds.set_node_values(device=self.device,region=r,name=n,values=a)

 def _ramp(self,which,target,step):
  current=getattr(self,which)
  previous_state=None;previous_bias=None
  while abs(target-current)>1e-10:
   goal=current+np.sign(target-current)*min(abs(target-current),step)
   snap=self._snapshot();ds.set_parameter(device=self.device,name={'vg':'gate_bias','vd':'drain_bias'}[which],value=float(goal))
   # Secant predictor transports the last converged state to the new bias.
   if which=='vd' and previous_state is not None and current>0.1:
    ratio=(goal-current)/(current-previous_bias)
    for (region,variable),values in snap.items():
     old=np.asarray(previous_state[(region,variable)]);now=np.asarray(values)
     if variable=='Potential':pred=now+ratio*(now-old)
     else:
      delta=np.clip(ratio*(np.log(np.maximum(now,1e-200))-np.log(np.maximum(old,1e-200))),-2.,2.)
      pred=now*np.exp(delta)
     ds.set_node_values(device=self.device,region=region,name=variable,values=pred.tolist())
   try:self._solve()
   except ds.error:
    self._restore(snap);ds.set_parameter(device=self.device,name={'vg':'gate_bias','vd':'drain_bias'}[which],value=float(current));step*=.5
    print('MOS reduce',which,step,flush=True)
    if step<1e-4:raise
    continue
   previous_state=snap;previous_bias=current
   current=float(goal);setattr(self,which,current);step=min(step*1.35,2. if which=='vg' else 20.)
   print('MOS bias',self.vg,self.vd,'Id_A_per_cm',self.currents()['drain'],flush=True)
   self.save_checkpoint(Path(__file__).resolve().parent/'mos_common_latest_checkpoint.npz')

 def solve_bias(self,vg=20.,vd=400.):
  self._ramp('vg',float(vg),.5)
  # Turn on high field continuously, to preserve the low-bias Newton seed.
  if ds.get_parameter(device=self.device,name='highfield')<1:
   for f in [.1,.3,.6,1.]:
    ds.set_parameter(device=self.device,name='highfield',value=f);self._solve()
  self._ramp('vd',float(vd),.05 if self.vd<1. else 5.)
  return self.currents()

 def save_checkpoint(self,path):
  data={'meta':np.array(json.dumps({'model_version':MODEL_VERSION,'material_parameters':MATERIAL_PARAMETERS,'name':self.device,'mesh_scale':self.mesh_scale,'vg':self.vg,'vd':self.vd,'highfield':ds.get_parameter(device=self.device,name='highfield')}))}
  for (r,n),a in self._snapshot().items():data[r+'_'+n]=np.asarray(a)
  data['sic_Temperature']=np.asarray(ds.get_node_model_values(device=self.device,region='sic',name='Temperature'))
  np.savez_compressed(path,**data)

 @classmethod
 def from_checkpoint(cls,path,name='sic_mos_common_restart'):
  data=np.load(path);meta=json.loads(str(data['meta']))
  if meta.get('model_version')!=MODEL_VERSION:
   print('Using prior-model checkpoint as initial guess; solving common-material equations.',flush=True)
  obj=cls(name=name,mesh_scale=meta['mesh_scale'],initial_gate=meta['vg'])
  obj.set_temperature(data['sic_Temperature'],solve=False)
  for r in ['sic','oxide']:
   for n in (['Potential','Electrons','Holes'] if r=='sic' else ['Potential']):
    ds.set_node_values(device=name,region=r,name=n,values=data[r+'_'+n].tolist())
  obj.vg=meta['vg'];obj.vd=meta['vd']
  ds.set_parameter(device=name,name='gate_bias',value=obj.vg);ds.set_parameter(device=name,name='drain_bias',value=obj.vd)
  ds.set_parameter(device=name,name='highfield',value=meta['highfield']);obj._solve()
  return obj

 def currents(self):
  return {c:sum(ds.get_contact_current(device=self.device,contact=c,equation=e) for e in ['ElectronContinuityEquation','HoleContinuityEquation']) for c in ['source','body','drain']}

 def export(self,path=None):
  d=self.device;r=self.region
  tri=np.array(ds.get_element_node_list(device=d,region=r),dtype=int)
  out={'model_version':np.array(MODEL_VERSION),'x_cm':self.x,'y_cm':self.y,'triangles':tri,'doping_cm3':self.doping}
  for key,n in [('potential_V','Potential'),('electrons_cm3','Electrons'),('holes_cm3','Holes'),('temperature_K','Temperature')]:
   out[key]=np.array(ds.get_node_model_values(device=d,region=r,name=n),dtype=float)
  for model in ['ElectricField','ElectronCurrent','HoleCurrent']:
   ds.element_from_edge_model(device=d,region=r,edge_model=model)
   for v in ['x','y']:
    vals=np.array(ds.get_element_model_values(device=d,region=r,name=model+'_'+v),dtype=float).reshape(-1,3).mean(axis=1)
    out[model+'_'+v]=vals
  out['Jx_A_cm2']=out['ElectronCurrent_x']+out['HoleCurrent_x'];out['Jy_A_cm2']=out['ElectronCurrent_y']+out['HoleCurrent_y']
  out['J_A_cm2']=np.hypot(out['Jx_A_cm2'],out['Jy_A_cm2'])
  out['vector_heat_W_cm3']=out['Jx_A_cm2']*out['ElectricField_x']+out['Jy_A_cm2']*out['ElectricField_y']
  ds.element_model(device=d,region=r,name='DiscreteJoulePower',equation='(ElectronCurrent+HoleCurrent)*ElectricField*ElementEdgeCouple/EdgeInverseLength')
  vertices=np.column_stack((self.x,self.y))[tri]
  area=0.5*np.abs(np.cross(vertices[:,1]-vertices[:,0],vertices[:,2]-vertices[:,0]))
  out['triangle_area_cm2']=area
  out['heat_W_cm3']=np.array(ds.get_element_model_values(device=d,region=r,name='DiscreteJoulePower')).reshape(-1,3).sum(axis=1)/area
  out['integrated_heat_W_per_cm']=np.array(np.dot(out['heat_W_cm3'],area))
  out['Nc_cm3']=1.8e19*(out['temperature_K']/300.)**1.5
  out['electron_degeneracy_ratio']=out['electrons_cm3']/out['Nc_cm3']
  out['contact_current_A_per_cm']=np.array(list(self.currents().values()))
  out['bias_V']=np.array([self.vg,self.vd]);out['gate_workfunction_eV']=np.array(4.1)
  if path:np.savez_compressed(path,**out)
  return out

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--drain',type=float,default=400.);p.add_argument('--gate',type=float,default=20.);p.add_argument('--mesh-scale',type=float,default=1.);p.add_argument('--temperature',type=float,default=300.);p.add_argument('--output',default='work_mos/mos_common_300K_400V.npz');a=p.parse_args()
 m=MOS2D(mesh_scale=a.mesh_scale)
 m.solve_bias(a.gate,a.drain)
 if a.temperature!=300:m.set_temperature(a.temperature)
 o=m.export(a.output)
 print('RESULT',json.dumps({'currents_A_per_cm':m.currents(),'max_J_A_cm2':float(o['J_A_cm2'].max()),'max_field_V_cm':float(np.hypot(o['ElectricField_x'],o['ElectricField_y']).max())}),flush=True)

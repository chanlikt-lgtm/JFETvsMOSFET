"""Conservative triangular FEM lattice heat solve for the Figure 8 example.

Units: centimetre, second, kelvin, joule, watt. Heat sources are element
values in W/cm^3; integrated energy is per cm of out-of-plane device width.
Electrical and thermal domains need not end at the same depth: an explicitly
assumed SiC substrate extension is appended below the electrical contacts.
This is a local lattice heat model, not an electron-energy transport solver.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve


@dataclass
class ThermalParameters:
    ambient_K: float = 300.0
    substrate_depth_um: float = 80.0
    density_kg_cm3: float = 0.00321
    kappa300_W_cmK: float = 3.7
    kappa_exponent: float = 1.3
    cp300_J_kgK: float = 690.0
    cp_increment_J_kgK: float = 500.0
    cp_scale_K: float = 500.0


class ThermalFEM:
    def __init__(self, x_cm, y_cm, triangles, parameters=None):
        self.parameters = parameters or ThermalParameters()
        self.electrical_nodes = len(x_cm)
        self.electrical_elements = len(triangles)
        x, y, tri = np.asarray(x_cm), np.asarray(y_cm), np.asarray(triangles, dtype=int)
        self.x, self.y, self.triangles = self._extend(x, y, tri)
        self.T = np.full(len(self.x), self.parameters.ambient_K)
        self.time_s = 0.0
        p = np.stack((self.x, self.y), axis=1)[self.triangles]
        signed2 = ((p[:,1,0]-p[:,0,0])*(p[:,2,1]-p[:,0,1])
                   -(p[:,2,0]-p[:,0,0])*(p[:,1,1]-p[:,0,1]))
        self.area = np.abs(signed2)/2
        if np.any(self.area <= 0):
            raise ValueError('Degenerate thermal triangle')
        b = np.stack((p[:,1,1]-p[:,2,1], p[:,2,1]-p[:,0,1], p[:,0,1]-p[:,1,1]), axis=1)
        c = np.stack((p[:,2,0]-p[:,1,0], p[:,0,0]-p[:,2,0], p[:,1,0]-p[:,0,0]), axis=1)
        self.unit_K = (b[:,:,None]*b[:,None,:]+c[:,:,None]*c[:,None,:])/(4*self.area[:,None,None])
        self.rows = np.repeat(self.triangles, 3, axis=1).ravel()
        self.cols = np.tile(self.triangles, (1,3)).ravel()
        self.volume = np.bincount(self.triangles.ravel(), weights=np.repeat(self.area/3,3), minlength=len(self.x))
        self.fixed = np.isclose(self.y, np.max(self.y), rtol=0, atol=1e-13)
        self.free = np.flatnonzero(~self.fixed)
        self.fixed_ids = np.flatnonzero(self.fixed)

    def _extend(self, x, y, tri):
        target=self.parameters.substrate_depth_um*1e-4
        if target <= y.max()+1e-13:
            return x.copy(),y.copy(),tri.copy()
        bottom=np.flatnonzero(np.isclose(y,y.max(),rtol=0,atol=1e-13))
        bottom=bottom[np.argsort(x[bottom])]
        if len(bottom)<2:raise ValueError('Need flat bottom interface for substrate extension')
        xs=list(x);ys=list(y);ts=list(tri)
        last=bottom.copy();depth=float(y.max());step=0.5e-4
        while depth < target-1e-13:
            depth=min(depth+step,target);step=min(step*1.35,8e-4)
            new=np.arange(len(xs),len(xs)+len(bottom))
            xs.extend(x[bottom]);ys.extend(np.full(len(bottom),depth))
            for i in range(len(bottom)-1):
                ts.extend([[last[i],last[i+1],new[i+1]], [last[i],new[i+1],new[i]]])
            last=new
        return np.asarray(xs),np.asarray(ys),np.asarray(ts,dtype=int)

    def enthalpy_density(self,T):
        """Integral Cv dT from 300 K, J/cm^3; differentiates to heat_capacity."""
        p=self.parameters;a=np.asarray(T)-300.0
        return p.density_kg_cm3*(p.cp300_J_kgK*a+p.cp_increment_J_kgK*(a+p.cp_scale_K*np.expm1(-a/p.cp_scale_K)))

    def heat_capacity(self,T):
        p=self.parameters
        return p.density_kg_cm3*(p.cp300_J_kgK+p.cp_increment_J_kgK*(-np.expm1(-(np.asarray(T)-300)/p.cp_scale_K)))

    def conductivity(self,T):
        p=self.parameters
        return p.kappa300_W_cmK*(np.asarray(T)/300.)**(-p.kappa_exponent)

    def stiffness(self,T):
        kt=self.conductivity(np.mean(T[self.triangles],axis=1))
        values=(self.unit_K*kt[:,None,None]).ravel()
        return coo_matrix((values,(self.rows,self.cols)),shape=(len(self.x),len(self.x))).tocsr()

    def source_vector(self,Q_W_cm3):
        q=np.asarray(Q_W_cm3,dtype=float)
        if q.size==self.electrical_elements:
            q=np.r_[q,np.zeros(len(self.triangles)-len(q))]
        if len(q)!=len(self.triangles):raise ValueError('Heat source does not match elements')
        return np.bincount(self.triangles.ravel(),weights=np.repeat(q*self.area/3,3),minlength=len(self.x))

    def step(self,dt_s,Q_W_cm3,tolerance_K=1e-6,max_iterations=40):
        if dt_s<=0:raise ValueError('Positive thermal timestep required')
        old=self.T.copy();new=old.copy();H0=self.enthalpy_density(old)
        F=self.source_vector(Q_W_cm3)
        free=self.free;fixed=self.fixed_ids
        for it in range(max_iterations):
            K=self.stiffness(new)
            C=self.volume*self.heat_capacity(new)/dt_s
            # Newton in enthalpy, Picard in the conductivity; nonlinear residual
            # contains the exact enthalpy difference rather than cp(T)*deltaT.
            residual=self.volume*(self.enthalpy_density(new)-H0)/dt_s+K@new-F
            matrix=diags(C)+K
            delta=spsolve(matrix[free][:,free],-residual[free])
            alpha=1.
            if np.any(new[free]+delta<100.):
                alpha=min(1.,float(np.min((new[free][delta<0]-100.)/(-delta[delta<0])))*.8)
            new[free]+=alpha*delta
            new[fixed]=self.parameters.ambient_K
            if np.max(np.abs(alpha*delta))<tolerance_K:break
        else:raise RuntimeError('Nonlinear thermal iteration did not converge')
        K=self.stiffness(new)
        residual=self.volume*(self.enthalpy_density(new)-H0)/dt_s+K@new-F
        power=float(F.sum())
        stored=float(np.dot(self.volume,self.enthalpy_density(new)-H0))
        outflow=float(-residual[fixed].sum())
        energy_residual=stored/dt_s+outflow-power
        self.T=new;self.time_s+=dt_s
        return dict(time_s=self.time_s,dt_s=dt_s,Tmax_K=float(new.max()),Tmin_K=float(new.min()),
                    power_W_cm=power,stored_J_cm=stored,bottom_outflow_W_cm=outflow,
                    energy_residual_W_cm=energy_residual,thermal_iterations=it+1,
                    free_residual_W_cm=float(np.max(np.abs(residual[free]))))

    @property
    def electrical_temperature(self):
        return self.T[:self.electrical_nodes].copy()


def verification():
    """Uniform heating has an exact enthalpy rise with insulated boundaries."""
    x=np.array([0.,1e-4,0.,1e-4]);y=np.array([0.,0.,1e-4,1e-4]);tri=np.array([[0,1,3],[0,3,2]])
    obj=ThermalFEM(x,y,tri,ThermalParameters(substrate_depth_um=1.))
    obj.fixed[:]=False;obj.free=np.arange(4);obj.fixed_ids=np.array([],dtype=int)
    out=obj.step(1e-6,np.full(2,1e9))
    expected=1e3
    error=float(np.max(np.abs(obj.enthalpy_density(obj.T)-expected))/expected)
    if error>1e-10:raise AssertionError(error)
    return {**out,'relative_enthalpy_error':error,'uniformity_K':float(np.ptp(obj.T))}


if __name__=='__main__':
    import json
    print(json.dumps(verification(),indent=2))

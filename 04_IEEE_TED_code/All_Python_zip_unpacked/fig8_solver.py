"""Conservative 2-D Poisson–drift–diffusion and transient heat solver.

Coordinates are built in micrometres. Material coefficients and carrier
densities use centimetre units. Reference densities are 1e16 cm^-3.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import splu, spsolve

Q = 1.602176634e-19
KBQ = 8.617333262145e-5  # k_B/q in V/K
EPS0 = 8.8541878128e-14  # F/cm
NREF = 1e16
T0 = 298.15
SOURCE = 1
DRAIN = 2
GATE = 3

@dataclass(frozen=True)
class Material:
    epsr: float
    nc: float
    nv: float
    gap0: float
    gap_a: float
    gap_b: float
    mun: tuple
    mup: tuple
    vsn: float
    vsp: float
    k300: float
    kpower: float
    density: float
    molar_mass: float
    cp_low: tuple
    cp_high: tuple | None = None

    def bands(self, temperature):
        vt = KBQ * temperature
        gap = self.gap0 - self.gap_a * temperature**2 / (temperature + self.gap_b)
        nc = self.nc * (temperature / 300)**1.5
        nv = self.nv * (temperature / 300)**1.5
        return vt, gap / 2, nc, nv

    def conductivity(self, temperature):
        return self.k300 * (temperature / 300)**(-self.kpower)

    def capacity(self, temperature):
        t = temperature / 1000
        def molar_cp(coeff):
            a, b, c, d, e = coeff
            return a + b*t + c*t**2 + d*t**3 + e/t**2
        cp = molar_cp(self.cp_low)
        if self.cp_high is not None:
            cp = np.where(t > 1., molar_cp(self.cp_high), cp)
        return cp * self.density / self.molar_mass

    def enthalpy(self, temperature):
        t = temperature / 1000
        def integral(u, coeff):
            a, b, c, d, e = coeff
            return 1000 * (a*u + b/2*u**2 + c/3*u**3 + d/4*u**4 - e/u)
        h = integral(t, self.cp_low) - integral(T0/1000, self.cp_low)
        if self.cp_high is not None:
            h = np.where(t > 1., integral(t, self.cp_high) - integral(1., self.cp_high) +
                         integral(1., self.cp_low) - integral(T0/1000, self.cp_low), h)
        return h * self.density / self.molar_mass


# (minimum, maximum, reference doping, doping exponent, minimum and maximum
# temperature exponents, reference-doping temperature exponent)
SIC = Material(9.7, 1.69e19, 2.5e19, 3.272, 6.5e-4, 1300,
               (40, 950, 2e17, .76, -.5, -2.4, 1.0),
               (15, 115, 1e18, .70, -.5, -2.2, 0.0),
               1.47e7, .69e7, 3.0, 1.26, 3.21, 40.0962,
               (20.55859, 64.57962, -52.98827, 16.95813, -.781847),
               (46.90222, 5.845968, -1.085410, .093021, -3.448876))
SI = Material(11.7, 2.8e19, 1.04e19, 1.17, 4.73e-4, 636,
              (52, 1417, 9.68e16, .68, -.5, -2.2, 0.0),
              (45, 470, 2.23e17, .70, -.5, -2.2, 0.0),
              1.05e7, .81e7, 1.48, 1.3, 2.33, 28.0855,
              (22.81719, 3.899510, -.082885, .042111, -.354063))


def edges(segments, refine):
    """Generate nonuniform, interface-aligned cell edges."""
    result = [segments[0][0]]
    for left, right, step in segments:
        count = max(1, round((right - left) / step * refine))
        result.extend(np.linspace(left, right, count + 1)[1:])
    return np.array(result)


def neutral(doping, vt, halfgap, nc, nv):
    """Boltzmann charge neutrality evaluated without cancellation."""
    ni = np.sqrt(nc * nv) * np.exp(-halfgap / vt)
    majority = np.hypot(doping / 2, ni) + abs(doping) / 2
    logmaj = np.log(majority)
    logmin = 2 * (np.log(np.sqrt(nc * nv)) - halfgap / vt) - logmaj
    logn = np.where(doping >= 0, logmaj, logmin)
    logp = np.where(doping >= 0, logmin, logmaj)
    psi = halfgap + vt * (logn - np.log(nc))
    return psi, logn - np.log(NREF), logp - np.log(NREF)


def log_bernoulli(a):
    """log B(a) and its derivative, including the large and small limits."""
    av = np.abs(a)
    small = av < 1e-3
    r = np.where(small, 1.0, av)
    logb_positive = np.log(r) - r - np.log(-np.expm1(-r))
    slope_positive = 1 / r - 1 / (-np.expm1(-r))
    logb = np.where(a >= 0, logb_positive, logb_positive + r)
    slope = np.where(a >= 0, slope_positive, -1 - slope_positive)
    logb[small] = (-a / 2 - a**2 / 24 + a**4 / 2880)[small]
    slope[small] = (-.5 - a / 12 + a**3 / 720)[small]
    return logb, slope


def difference_exp(a, b):
    """Exponentiate a signed difference without cancellation."""
    return np.exp(np.maximum(a, b)) * (-np.expm1(-np.abs(a-b))) * np.sign(a-b)


def derivative_operator(centres):
    """First derivative on a nonuniform line, one-sided at endpoints."""
    count = len(centres)
    row = np.arange(count)
    low = np.maximum(0, row - 1)
    high = np.minimum(count - 1, row + 1)
    dx = centres[high] - centres[low]
    return sp.coo_matrix((np.r_[-1/dx, 1/dx], (np.r_[row, row], np.r_[low, high])),
                         shape=(count, count)).tocsr()


def nested_order(cells):
    """Post-order a structured-grid separator tree for sparse LU."""
    ny, nx = cells.shape
    if min(nx, ny) == 0 or max(nx, ny) <= 4:
        return cells.ravel()
    if nx >= ny:
        mid = nx // 2
        first, second, separator = cells[:, :mid], cells[:, mid+1:], cells[:, mid]
    else:
        mid = ny // 2
        first, second, separator = cells[:mid], cells[mid+1:], cells[mid]
    return np.concatenate((nested_order(first), nested_order(second), separator.ravel()))


class Device:
    def __init__(self, kind, refin=1., channel_doping=3.5e16, surface_scale=1.):
        self.kind = kind
        if kind == "mos":
            self.mat = SIC
            self.xe = edges([(0,.30,.075),(.30,1.,.14),(1.,1.45,.09),(1.45,2.58,.12),
                             (2.58,2.8,.0275),(2.8,3.,.0125),(3.,3.28,.035),
                             (3.28,5.,.16)], refin)
            self.ye = edges([(0,.008,.001),(.008,.032,.004),(.032,.10,.0113),
                             (.10,.37,.045),(.37,1.,.07),(1.,3.,.17),(3.,9.,.25),
                             (9.,9.6,.12)], refin)
            self.gate_start, self.body_right, self.source_extension = 1.45, 3.0, 2.8
            self.body_depth, self.oxide, self.gate_offset = 1., .050, 1.45
            self.surface = (32 * surface_scale, .85, .024)
            self.plot_depth, self.thermal_depth = 6., 120.
        elif kind == "jfet":
            self.mat = SIC
            self.xe = edges([(0,.4,.10),(.4,.99,.065),(.99,1.6,.04),
                             (1.6,2.21,.04),(2.21,2.8,.065),(2.8,3.2,.10)], refin)
            self.ye = edges([(0,.45,.075),(.45,2.6,.18),(2.6,3.8,.06),
                             (3.8,4.8,.10),(4.8,13.8,.27),(13.8,15.8,.20)], refin)
            self.gate_start = None
            self.plot_depth, self.thermal_depth = 15.8, 120.
        else:
            self.mat = SI
            self.xe = edges([(0,.22,.055),(.22,.70,.08),(.70,.80,.025),
                              (.80,1.12,.02),(1.12,1.30,.03),(1.30,1.72,.07)], refin)
            self.ye = edges([(0,.008,.002),(.008,.045,.00925),(.045,.19,.029),
                             (.19,.80,.087),(.80,2.,.20),(2.,6.8,.32),
                             (6.8,7.6,.2)], refin)
            self.gate_start, self.body_right, self.source_extension = .70, 1.12, .80
            self.body_depth, self.oxide, self.gate_offset = .80, .030, .45
            self.surface = (350., 1.2, .028)
            self.plot_depth, self.thermal_depth = 7.6, 120.
        self.x, self.y = (self.xe[:-1] + self.xe[1:]) / 2, (self.ye[:-1] + self.ye[1:]) / 2
        self.dx, self.dy = np.diff(self.xe), np.diff(self.ye)
        self.nx, self.ny = len(self.x), len(self.y)
        self.count = self.nx * self.ny
        self.X, self.Y = np.meshgrid(self.x, self.y)
        cells = nested_order(np.arange(self.count).reshape(self.ny, self.nx))
        self.order = (cells[:,None] + self.count*np.arange(3)).ravel()
        self.cellarea = (self.dy[:,None] * self.dx[None,:]).ravel()
        self.doping, self.labels = self.geometry(channel_doping)
        self.construct_faces()
        self.construct_poisson()

    def geometry(self, channel_doping):
        x, y = self.X, self.Y
        if self.kind == "jfet":
            doping = np.full_like(x, 1.5e15)
            labels = np.zeros_like(x, dtype=int)
            source_width = (x >= .99) & (x <= 2.21)
            gates = (~source_width) & (y < 3.8)
            source = source_width & (y < .45)
            neck = source_width & (y < 3.8)
            drain = y >= 13.8
            doping[neck], doping[gates], doping[source], doping[drain] = (
                channel_doping, -1e19, 1e19, 1e19
            )
            labels[neck], labels[gates], labels[source], labels[drain] = 1, 2, 3, 4
        elif self.kind == "mos":
            doping = np.full_like(x, 1.5e15)
            labels = np.zeros_like(x, dtype=int)
            body = (x < self.body_right) & (y < self.body_depth)
            base_nplus = (x >= .30) & (x < 2.58) & (y < .37)
            ext_nplus = (x >= 2.58) & (x < self.source_extension) & (y < .10)
            bodytie = (x < .30) & (y < .37)
            drain = y >= 9.
            doping[body], doping[base_nplus | ext_nplus], doping[bodytie], doping[drain] = (
                -2.5e17, 1e19, -1e19, 1e19
            )
            labels[body], labels[base_nplus | ext_nplus], labels[bodytie], labels[drain] = 2, 3, 2, 4
        else:
            doping = np.full_like(x, 3e16)
            labels = np.zeros_like(x, dtype=int)
            body = (x < self.body_right) & (y < self.body_depth)
            source = (x >= .22) & (x < self.source_extension) & (y < .19)
            bodytie = (x < .22) & (y < .19)
            drain = y >= 6.8
            doping[body], doping[source], doping[bodytie], doping[drain] = (
                -4e17, 1e19, -1e19, 1e19
            )
            labels[body], labels[source], labels[bodytie], labels[drain] = 2, 3, 2, 4
        return doping.ravel(), labels

    def construct_faces(self):
        g = np.arange(self.count).reshape(self.ny, self.nx)
        i_x, j_x = g[:, :-1].ravel(), g[:, 1:].ravel()
        i_y, j_y = g[:-1, :].ravel(), g[1:, :].ravel()
        top = g[0]
        bot = g[-1]
        if self.kind == "jfet":
            top_s = (self.x > .99) & (self.x < 2.21)
            top_g = (self.x < .4) | (self.x > 2.8)
            iscontact = top_s | top_g
            top_types = np.where(top_s[iscontact], SOURCE, GATE)
        else:
            iscontact = self.x < self.gate_start
            top_types = np.full(np.count_nonzero(iscontact), SOURCE)
        self.ohmic_cell = np.r_[top[iscontact], bot]
        self.term_type = np.r_[top_types, np.full(self.nx, DRAIN)]
        contacts = self.count + np.arange(len(self.ohmic_cell))
        self.i = np.r_[i_x, i_y, self.ohmic_cell]
        self.j = np.r_[j_x, j_y, contacts]
        self.internal_count = len(i_x) + len(i_y)
        self.d = np.r_[np.tile(np.diff(self.x), self.ny),
                       np.repeat(np.diff(self.y), self.nx),
                       np.full(np.count_nonzero(iscontact), self.dy[0]/2),
                       np.full(self.nx, self.dy[-1]/2)]
        self.area = np.r_[np.repeat(self.dy, self.nx-1), np.tile(self.dx, self.ny-1),
                          self.dx[iscontact], self.dx]
        self.direction = np.r_[np.zeros(len(i_x), int), np.ones(len(i_y), int),
                               np.ones(len(contacts), int)]
        self.orient = np.ones(len(self.i))
        self.orient[self.internal_count:self.internal_count+len(top_types)] = -1
        left = np.arange(len(self.i))
        right = left[:self.internal_count]
        r0 = np.r_[self.i, self.j[right]]
        order = np.argsort(r0, kind='stable')
        self.row = r0[order]
        self.neighbor = np.r_[self.j, self.i[right]][order]
        self.face = np.r_[left, right][order]
        self.sign = np.r_[np.ones(len(left)), -np.ones(len(right))][order]
        self.row_start = np.searchsorted(self.row, np.arange(self.count))
        self.neighbor_local = self.neighbor < self.count
        self.cell_diag = np.arange(self.count)
        self.log_geom = np.log(self.area / self.d)
        self.internal = slice(0, self.internal_count)
        self.terminal = slice(self.internal_count, None)
        self.edge_axis_counts = len(i_x), len(i_y)
        self.osc_gate = top[self.x >= self.gate_start] if self.gate_start is not None else np.array([], dtype=int)
        self.osc_width = self.dx[self.x >= self.gate_start] if self.gate_start is not None else np.array([])
        # For velocity saturation estimate the transverse component from the
        # centre differences on the two incident cells. In the inversion
        # layer the normal confining field is excluded from lateral drift.
        gradient_y = sp.kron(derivative_operator(self.y), sp.eye(self.nx), format='csr')
        gradient_x = sp.kron(sp.eye(self.ny), derivative_operator(self.x), format='csr')
        gx_avg_j = np.r_[self.j[:self.internal_count], self.ohmic_cell]
        transverse = sp.vstack([
            (gradient_y[i_x] + gradient_y[j_x]) * .5,
            (gradient_x[self.i[len(i_x):]] + gradient_x[gx_avg_j[len(i_x):]]) * .5,
        ], format='csr')
        if self.gate_start is not None:
            fx = self.X.ravel()[i_x]
            fy = self.Y.ravel()[i_x]
            weight = np.where(fx >= self.gate_start, -np.expm1(-fy/.05), 1.0)
            transverse = sp.diags(np.r_[weight, np.ones(len(self.i)-len(i_x))]) @ transverse
        self.cross_grad = transverse.tocsr()

    def construct_poisson(self):
        aa = self.area / self.d
        i, j = self.i[self.internal], self.j[self.internal]
        ai = aa[self.internal]
        ib = self.ohmic_cell
        self.gate_cap = self.osc_width / (self.dy[0]/2 + self.oxide*self.mat.epsr/3.9) if len(self.osc_gate) else np.array([])
        boundary_diag = np.bincount(np.r_[ib, self.osc_gate],
                           weights=np.r_[aa[self.terminal], self.gate_cap], minlength=self.count)
        diagonal = (boundary_diag + np.bincount(i, weights=ai, minlength=self.count)
                                + np.bincount(j, weights=ai, minlength=self.count))
        self.poisson_scale = 1 / diagonal
        self.charge = self.cellarea * Q * NREF * 1e-8 / (EPS0 * self.mat.epsr) * self.poisson_scale
        p = sp.coo_matrix((np.r_[diagonal, -ai, -ai],
                   (np.r_[self.cell_diag, i, j], np.r_[self.cell_diag, j, i])),
                   shape=(self.count, self.count)).tocsr()
        self.poisson = sp.diags(self.poisson_scale) @ p

    def mobility(self, params, vt_cell, temperature, species):
        lo, hi, nr, ex, tlo, thi, tnr = params
        tr = temperature / 300
        minimum = lo * tr**tlo
        maximum = hi * tr**thi
        mob = minimum + (np.maximum(minimum, maximum) - minimum) / (
            1 + (abs(self.doping) / (nr * tr**tnr))**ex)
        if species == 1 and self.gate_start is not None:
            v0, power, depth = self.surface
            attenuation = np.where(self.X.ravel() >= self.gate_start,
                                   np.exp(-self.Y.ravel()/depth), 0.)
            mob = 1 / (1/mob + attenuation/(v0*tr**(-power)))
        mobi, mobj = mob[self.i], np.r_[mob, mob[self.ohmic_cell]][self.j]
        # Hole and electron bulk saturation speed share the weak assumed T dependence.
        sat0 = self.mat.vsn if species == 1 else self.mat.vsp
        face_vt = (vt_cell[self.i] + np.r_[vt_cell, vt_cell[self.ohmic_cell]][self.j]) / 2
        return (2 / (1/mobi + 1/mobj)), sat0 * (face_vt/KBQ/300)**(-.40)

    def setup(self, biases, temperature):
        temp = np.asarray(temperature).ravel()
        vt, halfgap, nc, nv = self.mat.bands(temp)
        reservoirs = self.ohmic_cell
        phi_b, logn_b, logp_b = neutral(self.doping[reservoirs], vt[reservoirs],
                                halfgap[reservoirs], nc[reservoirs], nv[reservoirs])
        phi_b = phi_b + np.asarray(biases)[self.term_type]
        rhs = np.bincount(np.r_[reservoirs, self.osc_gate],
            weights=np.r_[self.area[self.terminal] / self.d[self.terminal] * phi_b,
                          self.gate_cap * (biases[GATE] + getattr(self,'gate_offset',0.))],
            minlength=self.count) * self.poisson_scale
        vt_extended = np.r_[vt, vt[reservoirs]]
        band_extended = np.r_[halfgap, halfgap[reservoirs]]
        return {
            'vt': vt, 'logvt': np.log(vt_extended),
            'facevt': (vt_extended[self.i] + vt_extended[self.j]) / 2,
            'banddiff': band_extended[self.j] - band_extended[self.i],
            'bandcross': self.cross_grad @ halfgap * 1e4,
            'phib': phi_b, 'lognb': logn_b, 'logpb': logp_b,
            'rhs': rhs,
            'electron': self.mobility(self.mat.mun, vt, temp, 1),
            'hole': self.mobility(self.mat.mup, vt, temp, -1),
        }

    def equilibrium(self):
        temperature = np.full(self.count, T0)
        data = self.setup([0,0,0,0], temperature)
        vt, band, nc, nv = self.mat.bands(temperature)
        psi, _, _ = neutral(self.doping, vt, band, nc, nv)
        for iter_num in range(120):
            logn = np.log(nc/NREF) + (psi - band)/vt
            logp = np.log(nv/NREF) + (-band - psi)/vt
            n, p = np.exp(logn), np.exp(logp)
            residual = self.poisson @ psi + self.charge*(n-p-self.doping/NREF) - data['rhs']
            if np.max(np.abs(residual)) < 8e-12:
                return np.r_[psi, logn, logp]
            step = spsolve(self.poisson + sp.diags(self.charge*(n+p)/vt), -residual)
            psi += np.clip(step, -.14, .14)
        raise RuntimeError(f'{self.kind} equilibrium failed: {np.max(np.abs(residual))}')

    def transport(self, delta, cross, logden, datab, sign, jacobian=False):
        r, nb, face, direct = self.row, self.neighbor, self.face, self.sign
        a = sign * direct * delta[face] / datab['facevt'][face]
        lp, dp = log_bernoulli(a)
        lm, dm = log_bernoulli(-a)
        base, sat = datab['electron' if sign==1 else 'hole']
        field0 = delta / self.d * 1e4
        scale = np.hypot(np.hypot(field0, cross), 1.0)
        mobility = base / (1 + base * scale / sat)
        geomob = self.log_geom + np.log(mobility)
        logout = geomob[face] + lm
        login = geomob[face] + lp + logden[nb]
        # The log equation is a rescaling of exact finite-volume continuity.
        outmax = np.maximum.reduceat(logout, self.row_start)
        inmax = np.maximum.reduceat(login, self.row_start)
        outweights = np.exp(logout - outmax[r])
        inweights = np.exp(login - inmax[r])
        sout = np.add.reduceat(outweights, self.row_start)
        sin = np.add.reduceat(inweights, self.row_start)
        residual = (outmax + np.log(sout) + logden[:self.count]) - (inmax + np.log(sin))
        if not jacobian:
            return residual, mobility
        wo = outweights / sout[r]
        wi = inweights / sin[r]
        d_mu = -1 / ((sat/base + scale) * scale)
        w_par = d_mu * field0 * (1e4 / self.d)
        w_cross = d_mu * cross * 1e4
        derivative = (wo-wi)*w_par[face] - (wo*dm+wi*dp)*sign*direct/datab['facevt'][face]
        # derivative is with respect to the face orientation i -> j.
        di = -derivative * direct
        loc = self.neighbor_local
        dphi = sp.coo_matrix((np.r_[di, -di[loc]], (np.r_[r, r[loc]],
                                    np.r_[r, nb[loc]])), shape=(self.count,self.count)).tocsr()
        dphi += sp.coo_matrix(((wo-wi)*w_cross[face], (r,face)),
                              shape=(self.count,len(self.i))).tocsr() @ self.cross_grad
        dlog = sp.coo_matrix((np.r_[np.ones(self.count), -wi[loc]],
                             (np.r_[self.cell_diag, r[loc]], np.r_[self.cell_diag, nb[loc]])),
                             shape=(self.count,self.count)).tocsr()
        return residual, dphi, dlog

    def assemble(self, w, data, jacobian=False):
        psi, ln, lp = np.split(w, 3)
        n, p = np.exp(np.minimum(ln, 80)), np.exp(np.minimum(lp, 80))
        p_res = self.poisson @ psi + self.charge*(n - p - self.doping/NREF) - data['rhs']
        phi = np.r_[psi, data['phib']]
        delta = phi[self.j] - phi[self.i]
        cross = self.cross_grad @ psi * 1e4
        n_parts = self.transport(delta-data['banddiff'], cross-data['bandcross'],
                                np.r_[ln, data['lognb']]+data['logvt'], data, 1, jacobian)
        p_parts = self.transport(delta+data['banddiff'], cross+data['bandcross'],
                                np.r_[lp, data['logpb']]+data['logvt'], data, -1, jacobian)
        residual = np.r_[p_res, n_parts[0], p_parts[0]]
        if not jacobian:
            return residual
        jac = sp.bmat([[self.poisson, sp.diags(self.charge*n), sp.diags(-self.charge*p)],
                       [n_parts[1], n_parts[2], None],
                       [p_parts[1], None, p_parts[2]]], format='csc')
        return residual, jac

    def linear_step(self, jac, residual):
        order = self.order
        try:
            ordered = jac[order,:][:,order].tocsc()
            factor = splu(ordered, permc_spec='NATURAL', diag_pivot_thresh=.01)
            step = np.empty_like(residual)
            step[order] = factor.solve(-residual[order])
            scale = np.max(np.abs(residual))
            if np.max(np.abs(jac @ step + residual)) < 1e-6 * scale:
                return step
        except RuntimeError:
            pass
        return spsolve(jac, -residual)

    def solve(self, biases, temperature, guess, verbose=False):
        data = self.setup(biases, temperature)
        state = guess.copy()
        for iter_num in range(55):
            residual, jac = self.assemble(state, data, True)
            largest = np.max(np.abs(residual))
            merit = np.linalg.norm(residual) / np.sqrt(len(residual))
            if verbose:
                print(f'  {self.kind} {iter_num:2d}: {largest:.3e}, rms {merit:.3e}', flush=True)
            if largest < 2e-9:
                return state, largest
            step = self.linear_step(jac, residual)
            if not np.all(np.isfinite(step)):
                break
            alpha = 1.
            for _ in range(22):
                candidate = state + alpha * step
                new_res = self.assemble(candidate, data)
                new_merit = np.linalg.norm(new_res) / np.sqrt(len(new_res))
                if new_merit < merit*(1-1e-4*alpha):
                    state = candidate
                    break
                alpha *= .5
            else:
                break
        raise RuntimeError(f'{self.kind} solve failed, V={biases}, T={np.max(temperature):.1f} K, residual={largest:.3g}')

    def thermal_guess(self, state, old, new):
        """Predict log densities at fixed quasi-Fermi energies."""
        psi, ln, lp = np.split(state, 3)
        old_vt, old_band, old_nc, old_nv = self.mat.bands(old)
        new_vt, new_band, new_nc, new_nv = self.mat.bands(new)
        offset = (old_band-new_band)/new_vt
        ratio = old_vt/new_vt
        new_ln = np.log(new_nc/NREF) + ratio*(ln-np.log(old_nc/NREF)) + offset
        new_lp = np.log(new_nv/NREF) + ratio*(lp-np.log(old_nv/NREF)) + offset
        n, p = np.exp(np.minimum(ln,40)), np.exp(np.minimum(lp,40))
        # Shift the electrostatic predictor to retain the conducting majority
        # concentration while allowing the minority quasi-Fermi energy to move.
        correction = new_vt*(n*(ln-new_ln)-p*(lp-new_lp))/(n+p+.03)
        return np.r_[psi+correction, new_ln+correction/new_vt, new_lp-correction/new_vt]

    def follow_temperature(self, biases, old, new, state):
        if np.array_equal(old, new):
            return state
        t, dt = 0., 1.
        while t < 1.-1e-12:
            end = min(1.,t+dt)
            previous = old+t*(new-old)
            target = old+end*(new-old)
            guess = self.thermal_guess(state,previous,target)
            try:
                state = self.solve(biases,target,guess)[0]
            except RuntimeError:
                dt *= .5
                if dt < 1/512:
                    raise
                continue
            t = end
            dt *= 1.65
        return state

    def turn_on(self, biases, temperature, verbose=False):
        final = np.array(biases, dtype=float)
        # Ramp the gate with zero drain bias first. This avoids crossing the
        # off-state high-field branch when targeting the conducting pulse.
        # A JFET source bias is ramped jointly with its drain bias.
        if self.gate_start is not None:
            gate_target = np.array([0, 0, 0, final[GATE]])
            state = self.follow(np.zeros(4), gate_target, temperature, self.equilibrium(), verbose)
            return self.follow(gate_target, final, temperature, state, verbose)
        return self.follow(np.zeros(4), final, temperature, self.equilibrium(), verbose)

    def follow(self, start, target, temperature, state, verbose=False):
        diff = target - start
        maximum = np.max(abs(diff))
        if maximum == 0:
            return state
        t, dt = 0., min(1., .6/maximum)
        last_t, prev = None, None
        while t < 1.-1e-12:
            to = min(1., t+dt)
            control = start + to*diff
            guess = state if prev is None else state + (to-t)/(t-last_t)*(state-prev)
            try:
                update = self.solve(control, temperature, guess)[0]
            except RuntimeError:
                dt *= .5
                if dt * maximum < .002:
                    raise
                continue
            if verbose:
                print(f'{self.kind} bias {control[1:]} OK', flush=True)
            last_t, prev = t, state
            t, state = to, update
            dt *= 1.75
        return state

    def fluxes(self, w, biases, temperature):
        data = self.setup(biases, temperature)
        psi, ln, lp = np.split(w, 3)
        phi = np.r_[psi, data['phib']]
        delta = phi[self.j] - phi[self.i]
        cross = self.cross_grad @ psi * 1e4
        faces = []
        for sign, logc, boundary, material in [(1,ln,'lognb','electron'),(-1,lp,'logpb','hole')]:
            psi_drop = delta - sign*data['banddiff']
            transverse = cross - sign*data['bandcross']
            el = np.hypot(np.hypot(psi_drop/self.d*1e4, transverse), 1.)
            mu0, vs = data[material]
            mu = mu0 / (1 + mu0*el/vs)
            logden = np.r_[logc, data[boundary]] + data['logvt']
            a = sign*psi_drop/data['facevt']
            log_out = logden[self.i] + log_bernoulli(-a)[0]
            log_in = logden[self.j] + log_bernoulli(a)[0]
            faces.append(-sign * Q*NREF * mu/(self.d*1e-4) * difference_exp(log_out, log_in))
        return faces[0], faces[1], delta

    def evaluate(self, state, biases, temperature, residual):
        jn, jp, delta = self.fluxes(state, biases, temperature)
        faces = jn + jp
        jcells = np.zeros((2, self.count))
        enorm = np.zeros((2, self.count))
        cells_area = np.zeros((2, self.count))
        face_field = -delta / (1e-4*self.d)
        for ax in range(2):
            sel = self.direction == ax
            for select, node in [(sel, self.i),(sel[:self.internal_count], self.j[self.internal])]:
                up_to = len(select)
                cell = node[select]
                a = self.area[:up_to][select]
                o = self.orient[:up_to][select]
                jcells[ax] += np.bincount(cell, weights=faces[:up_to][select]*o*a, minlength=self.count)
                enorm[ax] += np.bincount(cell, weights=face_field[:up_to][select]*o*a, minlength=self.count)
                cells_area[ax] += np.bincount(cell, weights=a, minlength=self.count)
            if ax == 1 and len(self.osc_gate):
                # The MOS boundary is opaque to carriers but its displacement
                # flux is a Poisson face and contributes to the normal E map.
                metal_potential = biases[GATE] + self.gate_offset
                normal_e = ((metal_potential - state[self.osc_gate])
                            * self.gate_cap * 1e4 / self.osc_width)
                enorm[ax][self.osc_gate] += self.osc_width * normal_e
                cells_area[ax][self.osc_gate] += self.osc_width
        jcells /= cells_area
        enorm /= cells_area
        term_avg_out = np.bincount(self.term_type, weights=faces[self.terminal]*self.area[self.terminal],
                                minlength=4) / self.xe[-1]
        term_avg_e = np.bincount(self.term_type, weights=jn[self.terminal]*self.area[self.terminal],
                                minlength=4) / self.xe[-1]
        # Cell integral of J.E from the two half prisms on either side of
        # a shared face. This preserves the discrete electrical work sum.
        left_d = np.r_[np.tile(self.dx[:-1]/2,self.ny),
                       np.repeat(self.dy[:-1]/2,self.nx),
                       self.d[self.terminal]]
        right_d = np.r_[np.tile(self.dx[1:]/2,self.ny),
                        np.repeat(self.dy[1:]/2,self.nx)]
        work = faces * face_field * self.area
        heat = (np.bincount(self.i, weights=work*left_d, minlength=self.count)
                + np.bincount(self.j[self.internal], weights=work[self.internal]*right_d,
                              minlength=self.count))/self.cellarea
        div_flux = (np.bincount(self.i, weights=faces*self.area, minlength=self.count)
                   - np.bincount(self.j[self.internal], weights=faces[self.internal]*self.area[self.internal],
                                 minlength=self.count))
        sg_contacts = self.setup(biases, temperature)['phib']
        expected_work = -np.sum(faces[self.terminal] * self.area[self.terminal]*sg_contacts) / self.xe[-1]
        return {
            'state': state, 'Jn_faces': jn, 'Jp_faces': jp,
            'Jx': jcells[0].reshape(self.ny, self.nx),
            'Jy': jcells[1].reshape(self.ny, self.nx),
            'Jabs': np.hypot(*jcells).reshape(self.ny, self.nx),
            'Eabs': np.hypot(*enorm).reshape(self.ny, self.nx),
            'Ex': enorm[0].reshape(self.ny, self.nx),
            'Ey': enorm[1].reshape(self.ny, self.nx),
            'heat': heat.reshape(self.ny, self.nx),
            'terminal_out': term_avg_out, 'terminal_out_n': term_avg_e,
            'jdrain': -term_avg_out[DRAIN],
            'residual': residual,
            'current_balance': abs(np.sum(term_avg_out))/max(1,abs(term_avg_out[DRAIN])),
            'max_row_imbalance': np.max(np.abs(div_flux))/max(1,abs(term_avg_out[DRAIN])*self.xe[-1]),
            'power_areal': np.dot(heat, self.cellarea) * 1e-4/self.xe[-1],
            'power_face_integral': expected_work,
        }

    def result(self, biases, temperature, state):
        state, residual = self.solve(biases, temperature, state)
        return self.evaluate(state, biases, temperature, residual)


def bias(vs=0., vd=0., vg=0.):
    return np.array([0., vs, vd, vg])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probe', choices=['mos','jfet','lv'], default='mos')
    parser.add_argument('--verbose', action='store_true')
    parser.add_argument('--refine', type=float, default=1.)
    parser.add_argument('--output', type=Path, default=Path('run'))
    args = parser.parse_args()
    device = Device(args.probe, args.refine)
    args.output.mkdir(parents=True, exist_ok=True)
    temperature = np.full(device.count, T0)
    biases = {'mos': bias(vd=400,vg=20), 'jfet': bias(vs=.5,vd=400),
              'lv': bias(vd=.5,vg=20)}[args.probe]
    initial = device.turn_on(biases, temperature, args.verbose)
    result = device.result(biases, temperature, initial)
    print(args.probe, device.nx, device.ny, 'Jdrain:', result['jdrain'],
          'kcl:', result['current_balance'], 'max |E|:', np.max(result['Eabs']),
          'heat:', result['power_areal'], flush=True)
    np.savez_compressed(args.output / f'{args.probe}_probe.npz', x=device.x, y=device.y,
                        xe=device.xe, ye=device.ye, labels=device.labels, **result)


if __name__ == '__main__':
    main()

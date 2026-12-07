"""Conservative 2-D access and drift current for matched 4H-SiC trench cells.

Run with Python 3.10+, NumPy 2, SciPy, and Matplotlib:
    python trench_flow.py
Geometry and channel transport come from the companion run_comparison.py.
All calculations use cm, V, and A. Display lengths are in micrometres.
"""
from dataclasses import dataclass, replace
from pathlib import Path
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter
import numpy as np
from scipy.linalg import solve as linear_solve
from scipy.optimize import brentq
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from run_comparison import Cell, JfetChannel, MosChannel, UM, channel_law

ROOT = Path(__file__).resolve().parent
PLOTS, DATA = ROOT / "figures", ROOT / "data"
J_AVG = 250.0
OX_UM = MosChannel().tox / UM
EXIT_UM = 0.06
MOS_COLOR, JFET_COLOR = "#175788", "#a14529"
INK, MUTED = "#192a36", "#536675"


@dataclass(frozen=True)
class Outlet:
    kind: str
    width: float

    def coefficients(self, orders, cell):
        """Exact access-cosine coefficients of the fixed outlet flux."""
        normalized_mean = J_AVG * cell.pitch / cell.mesa
        factors = np.where(orders == 0, 1.0, np.sqrt(2))
        if self.kind == "MOSFET":
            ratios = orders * self.width / cell.mesa
            integral = np.sinc(ratios) + (np.sinc(ratios + 1) + np.sinc(ratios - 1)) / 2
        else:
            integral = np.cos(np.pi * orders / 2) * np.sinc(orders * self.width / (2 * cell.mesa))
        return factors * normalized_mean * integral

    def integrated_flux(self, left, right, cell):
        """Electron current per stripe width integrated over FV boundary faces."""
        if self.kind == "MOSFET":
            lo = np.clip(left + cell.mesa / 2, 0, self.width)
            hi = np.clip(right + cell.mesa / 2, 0, self.width)
            scale = np.pi / self.width
            fraction = (hi - lo + (np.sin(scale * hi) - np.sin(scale * lo)) / scale) / self.width
        else:
            overlap = np.minimum(right, self.width / 2) - np.maximum(left, -self.width / 2)
            fraction = np.maximum(0.0, overlap) / self.width
        return J_AVG * cell.pitch * fraction


def channel_profiles(cell):
    """Use the original gradual-channel law for the JFET at equal total J_D."""
    jfet = JfetChannel()
    vgate = 0.0
    current, _, limit = channel_law(vgate, jfet, cell)

    def core_width(z):
        z = np.atleast_1d(z)
        u = np.array([brentq(lambda v: current(v) - J_AVG * zz / cell.length,
                             0, limit, xtol=1e-14) for zz in z])
        vp = jfet.vp(cell)
        root = np.sqrt((jfet.vbi - vgate + u) / vp)
        width = cell.mesa * (1 - root)
        width_du = -cell.mesa / (2 * vp * root)
        _, slope, _ = channel_law(vgate, jfet, cell)
        du_dz = (J_AVG / cell.length) / np.array([slope(voltage) for voltage in u])
        return width, width_du * du_dz

    source_width = core_width(0)[0][0]
    exit_width = core_width(cell.length)[0][0]
    return core_width, source_width, exit_width


def radial_parts(k, depth, length, end_condition):
    """Stable sinh and cosh ratios measured from the input to a slab."""
    depth = np.atleast_1d(depth)
    exponential = np.exp(-np.outer(depth, k))
    reflected = np.exp(-2 * np.outer(length - depth, k))
    base = np.exp(-2 * length * k)
    denominator = 1 + base if end_condition == "cosh" else -np.expm1(-2 * length * k)
    return exponential * (1 - reflected) / denominator, exponential * (1 + reflected) / denominator


class Spreading:
    """Fourier mode matching at the opening between access and drift."""

    def __init__(self, cell, n_access, n_drift):
        self.cell = cell
        self.length = cell.depth - cell.cap - cell.length
        self.orders = np.arange(n_access + 1)
        self.k = np.pi * self.orders[1:] / cell.mesa
        beta = 2 * np.pi * np.arange(1, n_drift + 1) / cell.pitch
        self.beta = np.tile(beta, 2)
        self.n_drift = n_drift
        self.fill = cell.fill
        eta = self.fill * np.arange(1, n_drift + 1)[:, None]
        scaled_access = self.orders[None, :] / 2
        plus, minus = np.sinc(eta + scaled_access), np.sinc(eta - scaled_access)
        equivalent_scale = (np.sqrt(2) / 2) * np.where(self.orders == 0, 1.0, np.sqrt(2))
        cosine_overlap = equivalent_scale * np.cos(np.pi * scaled_access) * (plus + minus)
        sine_overlap = equivalent_scale * np.sin(np.pi * scaled_access) * (plus - minus)
        self.overlap = np.concatenate([cosine_overlap, sine_overlap], axis=0)
        self.drift_impedance = np.tanh(self.beta * cell.drift) / self.beta
        self.drift_restriction = (self.fill * self.overlap.T
                                  @ (self.drift_impedance[:, None] * self.overlap))
        self.coth = 1 / (self.k * np.tanh(self.k * self.length))
        e = np.exp(-self.k * self.length)
        self.csch = 2 * e / (self.k * -np.expm1(-2 * self.k * self.length))
        self.matrix = self.drift_restriction[1:, 1:] + np.diag(self.coth)

    def match(self, outlet):
        f = outlet.coefficients(self.orders, self.cell)
        rhs = self.csch * f[1:] - self.drift_restriction[1:, 0] * f[0]
        g = np.r_[f[0], linear_solve(self.matrix, rhs, assume_a="pos")]
        drift = self.fill * (self.overlap @ g)
        residual = self.csch * f[1:] - self.coth * g[1:] - self.drift_restriction[1:] @ g
        mean_exit = J_AVG * self.cell.drift + self.drift_restriction[0] @ g
        input_voltage = self.cell.rho_d * np.r_[mean_exit + f[0] * self.length,
                                                self.coth * f[1:] - self.csch * g[1:]]
        resistance = self.fill * (f @ input_voltage) / J_AVG**2
        return Flow(self, f, g, drift, resistance, self.cell.rho_d * np.max(np.abs(residual)))


@dataclass
class Flow:
    model: Spreading
    f: np.ndarray
    g: np.ndarray
    drift: np.ndarray
    resistance: float
    matching_residual_V: float

    def aperture(self, x):
        phase = np.outer(self.model.k, x + self.model.cell.mesa / 2)
        return self.g[0] + np.sqrt(2) * (self.g[1:] @ np.cos(phase))

    def drift_field(self, x, depth):
        m = self.model
        phase = np.outer(m.beta[:m.n_drift], x)
        sin_ratio, cos_ratio = radial_parts(m.beta, depth, m.cell.drift, "cosh")
        cosine, sine = np.sqrt(2) * np.cos(phase), np.sqrt(2) * np.sin(phase)
        basis = np.concatenate([cosine, sine])
        anti = np.concatenate([sine, -cosine]) / m.beta[:, None]
        jz = J_AVG + (cos_ratio * self.drift) @ basis
        jx = (sin_ratio * self.drift * m.beta) @ anti
        stream = J_AVG * x + (cos_ratio * self.drift) @ anti
        return jx, jz, stream

    def access_field(self, x, depth):
        m = self.model
        depth = np.atleast_1d(depth)
        phase = np.outer(m.k, x + m.cell.mesa / 2)
        s_top, c_top = radial_parts(m.k, depth, m.length, "sinh")
        s_bot, c_bot = radial_parts(m.k, m.length - depth, m.length, "sinh")
        cosine, sine = np.sqrt(2) * np.cos(phase), np.sqrt(2) * np.sin(phase)
        vertical = s_top * self.f[1:] + s_bot * self.g[1:]
        jz = self.f[0] + vertical @ cosine
        jx = (c_top * self.f[1:] - c_bot * self.g[1:]) @ sine
        stream = self.f[0] * (x + m.cell.mesa / 2) + (vertical / m.k) @ sine
        return jx, jz, stream

    def rms_nonuniformity(self, depth):
        _, cos_ratio = radial_parts(self.model.beta, depth, self.model.cell.drift, "cosh")
        return np.linalg.norm(cos_ratio * self.drift, axis=1) / J_AVG


def finite_volume(cell, outlets, dx, dz, cuts, *, return_resistance=False):
    """Independent structured FV check. Each shared face has one signed flux."""
    access = cell.depth - cell.cap - cell.length
    nx, n_access = round(cell.pitch / dx), round(access / dz)
    nz = n_access + round(cell.drift / dz)
    x = (np.arange(nx) + .5) * dx - cell.pitch / 2
    inside = (np.arange(nz)[:, None] >= n_access) | (np.abs(x) < cell.mesa / 2)
    indices = np.full(inside.shape, -1, dtype=int)
    size = np.count_nonzero(inside)
    indices[inside] = np.arange(size)
    right = np.roll(indices, -1, axis=1)
    use_x = inside & (right >= 0)
    use_z = inside[:-1] & inside[1:]
    a = np.r_[indices[use_x], indices[:-1][use_z]]
    b = np.r_[right[use_x], indices[1:][use_z]]
    conductance = np.r_[np.full(np.count_nonzero(use_x), dz / dx),
                        np.full(np.count_nonzero(use_z), dx / dz)] / cell.rho_d
    bottom = indices[-1]
    matrix = coo_matrix((np.r_[conductance, conductance, -conductance, -conductance,
                                np.full(nx, 2 * dx / (dz * cell.rho_d))],
                         (np.r_[a, b, a, b, bottom], np.r_[a, b, b, a, bottom])),
                        shape=(size, size)).tocsc()
    solver = splu(matrix)
    top = indices[0][inside[0]]
    x_top = x[inside[0]]
    loads = np.zeros((size, len(outlets)))
    for k, outlet in enumerate(outlets):
        loads[top, k] = outlet.integrated_flux(x_top - dx / 2, x_top + dx / 2, cell)
    potentials = solver.solve(loads)
    currents = []
    for depth in cuts:
        face = n_access + round(depth / dz)
        assert np.isclose((face - n_access) * dz, depth)
        currents.append((potentials[indices[face - 1]] - potentials[indices[face]])
                        / (dz * cell.rho_d))
    if return_resistance:
        # At a Neumann input face the load is prescribed at the boundary,
        # half a cell above the centre where the unknown potential lives.
        face_potential = potentials[top] + loads[top] * cell.rho_d * dz / (2 * dx)
        power = np.sum(loads[top] * face_potential, axis=0)
        return x, currents, power / (cell.pitch * J_AVG**2)
    return x, currents


def export(fig, name):
    fig.savefig(PLOTS / (name + ".pdf"), bbox_inches="tight", pad_inches=.10)
    fig.savefig(PLOTS / (name + ".png"), dpi=210, bbox_inches="tight", pad_inches=.10)
    plt.close(fig)


def figures(cell, flows, core_width):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10.2, "axes.labelsize": 10.5,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED,
        "ytick.color": MUTED, "axes.edgecolor": "#8fa0a8", "pdf.fonttype": 42,
        "legend.frameon": False,
    })
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.8), layout="constrained", sharey=True)
    xdim, zdim = cell.pitch / UM, cell.depth / UM
    x_a = np.linspace(-cell.mesa / 2, cell.mesa / 2, 241)
    x_d = np.linspace(-cell.pitch / 2, cell.pitch / 2, 501)
    z0 = cell.cap + cell.length
    a_space = np.linspace(0.0003, (cell.depth - z0) / UM - .0005, 125) * UM
    d_space = np.linspace(0.001, 4.3 - zdim, 325) * UM
    ch_space = np.linspace(0, cell.length, 180)
    core, slope = core_width(ch_space)
    jc = J_AVG * cell.pitch / core
    jcx = (jc * slope / core)[:, None] * x_a
    in_core = np.abs(x_a) <= core[:, None] / 2
    c_norm = LogNorm(150, 11000)
    cmap = plt.get_cmap("viridis")
    for k, (ax, flow) in enumerate(zip(axes, flows)):
        mos = k == 0
        left, right = -cell.mesa / (2 * UM), cell.mesa / (2 * UM)
        for xmin, xmax in ((-xdim/2, left), (right, xdim/2)):
            ax.add_patch(Rectangle((xmin, 0), xmax - xmin, zdim,
                                   color="#e2e8eb" if mos else "#dce4e9", lw=0))
            if mos:
                xi = xmax - OX_UM if xmin < 0 else xmin
                ax.add_patch(Rectangle((xi, 0), OX_UM, zdim,
                                       color="#8562aa", lw=0))
        ax.add_patch(Rectangle((left, 0), right - left, cell.cap / UM,
                               color="#c3d0da", lw=0))
        ax.add_patch(Rectangle((left, cell.cap / UM), right - left, cell.length / UM,
                               color="#f0e8ed" if mos else "#f3e8db", lw=0))
        ax.text(0, 0.095, "$n^+$ source", fontsize=8.6, ha="center", va="center", color=INK)
        if mos:
            ax.text(-1.65, .37, "Gate", color=MUTED, fontsize=8.8, ha="center")
            ax.text(1.57, .37, "Passive side", color=MUTED, fontsize=8.8, ha="center")
            ax.text(.10, .68, "$p$ body", color=MUTED, fontsize=8.1, ha="center")
            ax.plot([left, left], [cell.cap / UM, z0 / UM], color="#be491b",
                    lw=2.7, zorder=7, solid_capstyle="butt")
            ax.annotate("Inversion\nsheet", xy=(left, .72), xytext=(-1.66, .82),
                        color=MOS_COLOR, fontsize=8.9, ha="center", va="center",
                        arrowprops={"arrowstyle":"-", "color":MOS_COLOR, "lw":1.05})
            ax.annotate("", xy=(left, 1.09), xytext=(left, .33),
                        arrowprops={"arrowstyle":"-|>", "color":"#be491b", "lw":1.45})
        else:
            ax.text(-1.65, .37, "$p^+$ gate", color=MUTED, fontsize=8.8, ha="center")
            ax.text(1.56, .37, "$p^+$ gate", color=MUTED, fontsize=8.8, ha="center")
            ax.text(-1.52, .80, "Depleted\nsides", color=JFET_COLOR, fontsize=8.9,
                    ha="center", va="center")
            ax.annotate("", xy=(-.51, .72), xytext=(-1.04, .72),
                        arrowprops={"arrowstyle":"-", "color":JFET_COLOR, "lw":1.0})
            ax.text(1.55, .82, "Neutral\ncore", color=JFET_COLOR, fontsize=8.9,
                    ha="center", va="center")
            ax.annotate("", xy=(.23, .73), xytext=(1.0, .76),
                        arrowprops={"arrowstyle":"-", "color":JFET_COLOR, "lw":1.0})
            magnitude = np.ma.masked_where(~in_core, np.hypot(jcx, jc[:, None]))
            ax.pcolormesh(x_a / UM, (cell.cap + ch_space) / UM, magnitude,
                          cmap=cmap, norm=c_norm, shading="nearest", rasterized=True)
        jxa, jza, a_stream = flow.access_field(x_a, a_space)
        jxd, jzd, d_stream = flow.drift_field(x_d, d_space)
        ax.pcolormesh(x_a / UM, (z0 + a_space) / UM, np.hypot(jxa, jza),
                      cmap=cmap, norm=c_norm, shading="nearest", rasterized=True)
        mapped = ax.pcolormesh(x_d / UM, zdim + d_space / UM, np.hypot(jxd, jzd),
                              cmap=cmap, norm=c_norm, shading="nearest", rasterized=True)
        side_value = flow.drift_field(np.array([-cell.mesa / 2]), np.array([0]))[2][0, 0]
        throughput = J_AVG * cell.pitch
        levels = side_value + np.linspace(.09, .91, 9) * throughput
        line_args = dict(levels=levels, colors="#f1f4f2", linestyles="solid",
                         linewidths=.67, alpha=.95)
        ax.contour(x_a / UM, (z0 + a_space) / UM, a_stream + side_value, **line_args)
        drift_lines = ax.contour(x_d / UM, zdim + d_space / UM, d_stream, **line_args)
        if not mos:
            ch_stream = np.clip(jc[:, None] * (x_a + core[:, None] / 2), 0, throughput)
            ax.contour(x_a / UM, (cell.cap + ch_space) / UM, ch_stream + side_value, **line_args)
        for path in drift_lines.get_paths():
            vertices = path.vertices
            if len(vertices) < 5:
                continue
            for target in (2.10, 3.26):
                index = int(np.argmin(np.abs(vertices[:, 1] - target)))
                if abs(vertices[index, 1] - target) < .025 and 1 <= index < len(vertices) - 2:
                    prev = vertices[max(0, index - 3)]
                    next_v = vertices[min(len(vertices) - 1, index + 3)]
                    start, end = (prev, next_v) if prev[1] <= next_v[1] else (next_v, prev)
                    ax.annotate("", xy=end, xytext=start, zorder=6,
                                arrowprops={"arrowstyle":"-|>", "color":"white",
                                            "mutation_scale":8, "lw":.7, "shrinkA":0, "shrinkB":0})
        ax.hlines(zdim, -xdim/2, xdim/2, color="#192a36", lw=.66, alpha=.85)
        ax.set(xlim=(-xdim/2, xdim/2), ylim=(4.3, 0), xlabel="Transverse position x  (µm)",
               yticks=[0, 1, 1.5, 2, 3, 4])
        ax.set_aspect("equal", adjustable="box")
        ax.set_title("(a) Trench MOSFET  |  gate +15 V" if mos else
                     "(b) Trench JFET  |  gate 0 V", loc="left", pad=10, weight="bold")
    axes[0].set_ylabel("Depth below source z  (µm)")
    fig.colorbar(mapped, ax=axes, label="Electron-current magnitude  (A/cm²)",
                 extend="both", shrink=.85, pad=.024, ticks=[150,250,500,1000,3000,10000],
                 format=FuncFormatter(lambda v, _: f"{v:,.0f}"))
    fig.suptitle("2D on-state current at the same 250 A/cm²", fontsize=16.0, weight="bold")
    export(fig, "SiC_2D_Current_Flow")

    fig, axes = plt.subplots(1, 3, figsize=(11.3, 3.35), layout="constrained")
    for ax, depth in zip(axes[:2], (.25, 1.5)):
        for label, flow, color in zip(("MOSFET", "JFET"), flows, (MOS_COLOR, JFET_COLOR)):
            vertical = flow.drift_field(x_d, [depth * UM])[1][0]
            ax.plot(x_d / UM, vertical, label=label, color=color, lw=2)
        ax.axhline(J_AVG, color="#8797a2", lw=.95, ls=":")
        ax.set(title=f"{depth:g} µm into drift", xlabel="Transverse position x  (µm)",
               xlim=(-2.5, 2.5))
    axes[0].set_ylabel("Downward current density  (A/cm²)")
    axes[0].legend(loc="upper right")
    depth = np.linspace(.10, 4.2, 220)
    for label, flow, color in zip(("MOSFET", "JFET"), flows, (MOS_COLOR, JFET_COLOR)):
        axes[2].semilogy(depth, 100 * flow.rms_nonuniformity(depth * UM),
                         color=color, lw=2, label=label)
    axes[2].axhline(5, color="#8797a2", ls=":", lw=1)
    axes[2].text(4.12, 5.6, "5% RMS", ha="right", color=MUTED, fontsize=8.6)
    axes[2].set(title="Current approaches uniform flow", xlabel="Depth into drift  (µm)",
                ylabel="RMS deviation from mean  (%)", xlim=(0, 4.2))
    for ax in axes:
        ax.grid(color="#dfe6e9", lw=.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.title.set_fontweight("bold")
    export(fig, "current_density_cuts")


def csv_file(name, headers, rows):
    with (DATA / name).open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        writer.writerows(rows)


def metrics_and_checks(cell, outlets, flows, lower_resolution):
    x = np.linspace(-cell.pitch / 2, cell.pitch / 2, 2001)
    cuts = np.array([.25, .5, 1.0, 1.5, 2.5, 4]) * UM
    jz_columns, metrics = [], {}
    fv_errors = {}
    for dx_um in (.025, .0125):
        x_fv, fv = finite_volume(cell, outlets, dx_um * UM, .025 * UM, cuts[[0, 3]])
        for ki, (outlet, flow) in enumerate(zip(outlets, flows)):
            errors = []
            for dj, d_cut in enumerate(cuts[[0, 3]]):
                predicted = flow.drift_field(x_fv, [d_cut])[1][0]
                errors.append(np.sqrt(np.mean((predicted - fv[dj][:, ki])**2)) / J_AVG)
                assert abs(np.mean(fv[dj][:, ki]) / J_AVG - 1) < 1e-9
            fv_errors[outlet.kind + f"_{dx_um:g}um"] = errors
    for outlet, flow, base in zip(outlets, flows, lower_resolution):
        vertical = flow.drift_field(x, cuts)[1]
        old_vertical = base.drift_field(x, cuts)[1]
        convergence = float(np.max(np.abs(vertical - old_vertical)) / J_AVG)
        mean_check = np.trapezoid(vertical, x, axis=1) / cell.pitch
        flux_error = float(np.max(abs(mean_check - J_AVG) / J_AVG))
        assert flux_error < 1e-12
        assert convergence < .006
        assert flow.matching_residual_V < 1e-12
        assert max(fv_errors[outlet.kind + "_0.0125um"]) < .02
        rms_depth = brentq(lambda d: flow.rms_nonuniformity(d * UM)[0] - .05, .02, 7)
        metrics[outlet.kind] = {
            "outlet_width_um": outlet.width / UM,
            "peak_jz_at_drift_0p25um_Acm2": float(vertical[0].max()),
            "x_at_peak_0p25um_um": float(x[np.argmax(vertical[0])] / UM),
            "peak_jz_at_drift_0p25um_over_mean": float(vertical[0].max() / J_AVG),
            "peak_jz_at_drift_1p5um_Acm2": float(vertical[3].max()),
            "peak_jz_at_drift_1p5um_over_mean": float(vertical[3].max() / J_AVG),
            "rms_1p5um_pct": float(100 * flow.rms_nonuniformity(1.5 * UM)[0]),
            "depth_to_5pct_rms_um": rms_depth,
            "flux_conservation_relative_error": flux_error,
            "max_change_in_refinement_over_mean": convergence,
            "projected_potential_match_residual_V": flow.matching_residual_V,
            "access_plus_drift_input_power_resistance_mohm_cm2": 1e3 * flow.resistance,
        }
        jz_columns.extend((outlet.kind, d / UM, xi / UM, j)
                          for d, row in zip(cuts, vertical) for xi, j in zip(x[::4], row[::4]))
    csv_file("drift_cuts.csv", ["device", "depth_into_drift_um", "x_um", "Jz_electron_A_per_cm2"],
             jz_columns)
    rows = []
    z0, z_drift = (cell.cap + cell.length) / UM, cell.depth / UM
    map_depth = np.r_[np.arange(z0 + .015, z_drift, .015),
                      np.arange(z_drift + .025, z_drift + 2.801, .025)]
    for outlet, flow in zip(outlets, flows):
        for local_to, chosen in ((z0, map_depth[map_depth < z_drift - 1e-9]),
                                 (z_drift, map_depth[map_depth > z_drift + 1e-9])):
            if local_to == z0:
                map_x = np.linspace(-cell.mesa / 2, cell.mesa / 2, 141)
                jx, jz, _ = flow.access_field(map_x, (chosen - local_to) * UM)
            else:
                map_x = np.linspace(-cell.pitch / 2, cell.pitch / 2, 251)
                jx, jz, _ = flow.drift_field(map_x, (chosen - local_to) * UM)
            rows.extend((outlet.kind, z, xx / UM, jxx, jzz, np.hypot(jxx, jzz))
                        for z, horiz, vert in zip(chosen, jx, jz)
                        for xx, jxx, jzz in zip(map_x, horiz, vert))
    csv_file("access_and_drift_vectors.csv", ["device", "depth_below_source_um", "x_um",
             "Jx_electron_A_per_cm2", "Jz_electron_A_per_cm2", "J_magnitude_A_per_cm2"], rows)
    return metrics, fv_errors


def main():
    PLOTS.mkdir(exist_ok=True)
    DATA.mkdir(exist_ok=True)
    cell = Cell()
    core, source_width, exit_width = channel_profiles(cell)
    outlets = Outlet("MOSFET", EXIT_UM * UM), Outlet("JFET", exit_width)
    low, high = Spreading(cell, 116, 500), Spreading(cell, 232, 1000)
    flows = [high.match(o) for o in outlets]
    metrics, fv = metrics_and_checks(cell, outlets, flows, [low.match(o) for o in outlets])
    assert np.max(np.abs(flows[1].drift[high.n_drift:])) < 1e-10
    rectangular = replace(cell, mesa=cell.pitch)
    uniform_flow = Spreading(rectangular, 20, 50).match(Outlet("JFET", rectangular.mesa))
    x_probe = np.linspace(-cell.pitch / 2, cell.pitch / 2, 51)
    jx, jz, _ = uniform_flow.drift_field(x_probe, [.1 * UM, 5 * UM])
    assert np.max(np.abs(jx)) < 1e-10 and np.max(np.abs(jz - J_AVG)) < 1e-10
    assert np.max(np.abs(flows[0].access_field(np.array([-cell.mesa/2, cell.mesa/2]),
                                              np.array([.12 * UM]))[0])) < 1e-10
    profile_widths = []
    x = np.linspace(-cell.pitch / 2, cell.pitch / 2, 2001)
    for delta_um in (.03, .06, .12):
        flow = high.match(Outlet("MOSFET", delta_um * UM))
        jp = float(flow.drift_field(x, [.25 * UM])[1].max())
        uniform = brentq(lambda d: flow.rms_nonuniformity(d * UM)[0] - .05, .02, 7)
        profile_widths.append((delta_um, jp, uniform))
    intrinsic_drops = {}
    for name, device, gate in (("MOSFET", MosChannel(), 15), ("JFET", JfetChannel(), 0)):
        intrinsic, _, limit = channel_law(gate, device, cell)
        intrinsic_drops[name] = brentq(lambda v: intrinsic(v) - J_AVG, 0, limit)
    result = {
        "average_electron_current_A_per_cm2": J_AVG,
        "intrinsic_channel_drops_V": intrinsic_drops,
        "JFET_core_width_source_um": source_width / UM,
        "JFET_core_width_exit_um": exit_width / UM,
        "baseline_metrics": metrics,
        "fv_rms_errors_vs_mean_at_0p25_and_1p5um": fv,
        "mos_outlet_width_sweep_um_peak_0p25_and_depth_to_5pct": profile_widths,
    }
    (DATA / "validation.json").write_text(json.dumps(result, indent=2) + "\n")
    figures(cell, flows, core)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

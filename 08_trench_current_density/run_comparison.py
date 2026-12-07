"""Analytic equal-geometry 4H-SiC trench MOSFET and JFET comparison.

Run: python run_comparison.py
Dependencies: Python >=3.10, NumPy >=2, SciPy, Matplotlib.
Model units: cm, V, A, F, K. Figures and CSV files regenerate in place.
"""
from dataclasses import dataclass, replace
from pathlib import Path
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import AutoMinorLocator
import numpy as np
from scipy.integrate import cumulative_trapezoid, quad
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parent
PLOTS, DATA = ROOT / "figures", ROOT / "data"
Q = 1.602176634e-19
EPS0 = 8.8541878128e-14
EPS_SIC = 9.7 * EPS0
EPS_OX = 3.9 * EPS0
UM = 1e-4
NM = 1e-7
UT = 8.617333262e-5 * 298.15
EG, NC, NV = 3.26, 1.66e19, 2.50e19
NI = np.sqrt(NC * NV) * np.exp(-EG / (2 * UT))
MOS = "#175886"
JFET = "#a04425"
INK = "#182735"
MUTED = "#566775"
GRID = "#dce4e8"


@dataclass(frozen=True)
class Cell:
    pitch: float = 5.0 * UM
    mesa: float = 1.4 * UM
    depth: float = 1.5 * UM
    cap: float = 0.2 * UM
    length: float = 1.0 * UM
    drift: float = 12.0 * UM
    nd: float = 8.0e15
    mu_d: float = 900.0
    substrate: float = 150 * UM
    rho_sub: float = 0.020
    area: float = 0.080

    @property
    def rho_d(self):
        return 1 / (Q * self.mu_d * self.nd)

    @property
    def fill(self):
        return self.mesa / self.pitch


@dataclass(frozen=True)
class MosChannel:
    tox: float = 50 * NM
    na: float = 1.0e17
    mu: float = 40.0
    walls: int = 1
    gate_work: float = 4.15
    affinity: float = 3.70
    q_fixed: float = 0.0

    @property
    def cox(self):
        return EPS_OX / self.tox

    @property
    def phi_f(self):
        return UT * np.log(self.na / NI)

    @property
    def vfb(self):
        ec_minus_ei = EG / 2 + (UT / 2) * np.log(NC / NV)
        phi_semiconductor = self.affinity + ec_minus_ei + self.phi_f
        return self.gate_work - phi_semiconductor - self.q_fixed / self.cox

    @property
    def gamma(self):
        return np.sqrt(2 * EPS_SIC * Q * self.na) / self.cox

    @property
    def vt(self):
        s0 = np.sqrt(2 * self.phi_f)
        return self.vfb + s0**2 + self.gamma * s0


@dataclass(frozen=True)
class JfetChannel:
    nd: float = 2.0e16
    na_gate: float = 1.0e18
    mu: float = 750.0

    @property
    def vbi(self):
        return UT * np.log(self.na_gate * self.nd / NI**2)

    def vp(self, cell):
        half = cell.mesa / 2
        return Q * self.nd * half**2 * (1 + self.nd / self.na_gate) / (2 * EPS_SIC)

    def vt(self, cell):
        return self.vbi - self.vp(cell)


def spreading(cell, terms=600):
    n = np.arange(1, terms + 1)
    k = 2 * np.pi * n / cell.pitch
    return 2 * cell.rho_d * np.sum(np.sinc(n * cell.fill)**2 * np.tanh(k * cell.drift) / k)


def resistance_parts(cell):
    access_length = cell.depth - cell.cap - cell.length
    if access_length < -1e-12 or not (0 < cell.fill <= 1):
        raise ValueError("Cell dimensions do not define a valid access column.")
    return {
        "drift_1d": cell.rho_d * cell.drift,
        "spreading": spreading(cell),
        "access": cell.rho_d * max(0, access_length) / cell.fill,
        "substrate": cell.rho_sub * cell.substrate,
    }


def mos_voltage_limit(gate, mos):
    if gate <= mos.vt:
        return 0.0
    x = gate - mos.vfb
    root = 2 * x / (np.sqrt(mos.gamma**2 + 4 * x) + mos.gamma)
    return root**2 - 2 * mos.phi_f


def jfet_voltage_limit(gate, jfet, cell):
    if gate >= jfet.vbi:
        raise ValueError("The depletion-only JFET model excludes gate bias at or above Vbi.")
    return max(0, gate - jfet.vt(cell))


def mos_slope(v, gate, mos, cell):
    surface = 2 * mos.phi_f + v
    charge = mos.cox * max(0.0, gate - mos.vfb - surface - mos.gamma * np.sqrt(surface))
    return mos.walls * mos.mu * charge / (cell.pitch * cell.length)


def jfet_slope(v, gate, jfet, cell):
    width_fraction = max(0.0, 1 - np.sqrt((jfet.vbi - gate + v) / jfet.vp(cell)))
    return Q * jfet.mu * jfet.nd * cell.fill * width_fraction / cell.length


def mos_integral(v, gate, mos, cell):
    # ((s + v)^(3/2) - s^(3/2)) / v, with cancellation avoided at small v.
    s = 2 * mos.phi_f
    root, root0 = np.sqrt(s + v), np.sqrt(s)
    power_difference = v * (root**2 + root * root0 + s) / (root + root0)
    prefactor = mos.walls * mos.mu * mos.cox / (cell.pitch * cell.length)
    return prefactor * ((gate - mos.vfb - s) * v - v**2 / 2
                        - 2 * mos.gamma * power_difference / 3)


def jfet_integral(v, gate, jfet, cell):
    b = jfet.vbi - gate
    root, root0 = np.sqrt(b + v), np.sqrt(b)
    power_difference = v * (root**2 + root * root0 + b) / (root + root0)
    prefactor = Q * jfet.mu * jfet.nd * cell.fill / cell.length
    return prefactor * (v - 2 * power_difference / (3 * np.sqrt(jfet.vp(cell))))


def channel_law(gate, device, cell):
    if isinstance(device, MosChannel):
        limit = mos_voltage_limit(gate, device)

        def current(v):
            return mos_integral(min(v, limit), gate, device, cell)

        def slope(v):
            return mos_slope(v, gate, device, cell)
    else:
        limit = jfet_voltage_limit(gate, device, cell)

        def current(v):
            return jfet_integral(min(v, limit), gate, device, cell)

        def slope(v):
            return jfet_slope(v, gate, device, cell)
    return current, slope, limit


def resistance_zero(gate, device, cell, series):
    _, slope, _ = channel_law(gate, device, cell)
    conductance = slope(0)
    if conductance <= 0:
        return np.inf
    return series + 1 / conductance


def terminal_current(vds, gate, device, cell, series):
    current, _, limit = channel_law(gate, device, cell)
    if limit == 0 or vds == 0:
        return 0.0
    if vds >= limit + series * current(limit):
        return current(limit)
    drop = brentq(lambda v: v + series * current(v) - vds, 0, min(limit, vds),
                  xtol=1e-14)
    return current(drop)


def terminal_voltage(current_density, gate, device, cell, series):
    current, _, limit = channel_law(gate, device, cell)
    if current_density == 0:
        return 0.0
    if limit == 0 or current_density > current(limit):
        return np.nan
    drop = brentq(lambda v: current(v) - current_density, 0, limit, xtol=1e-14)
    return drop + series * current_density


def field_profile(total_drop, cell, n=4097):
    slope = Q * cell.nd / EPS_SIC
    depletion = min(cell.drift, np.sqrt(2 * total_drop / slope))
    z = np.linspace(0, depletion, n)
    peak = total_drop / depletion + slope * depletion / 2
    return z, np.maximum(0.0, peak - slope * z)


def chynoweth(field):
    # Hatakeyama et al., Table I, field parallel to 4H-SiC [0001].
    inverse = np.divide(1.0, field, out=np.full_like(field, np.inf),
                        where=field > 0)
    return 1.76e8 * np.exp(-3.30e7 * inverse), 3.41e8 * np.exp(-2.50e7 * inverse)


def ionization(total_drop, cell, n=4097):
    z, e = field_profile(total_drop, cell, n)
    alpha_n, alpha_p = chynoweth(e)
    exponent = cumulative_trapezoid(alpha_n - alpha_p, z, initial=0)
    hole_boundary = np.trapezoid(alpha_p * np.exp(exponent[-1] - exponent), z)
    electron_integral = np.trapezoid(alpha_n * np.exp(-exponent), z)
    return hole_boundary, electron_integral


def avalanche(cell, n=4097):
    return brentq(lambda v: ionization(v, cell, n)[1] - 1, 600, 3300,
                  xtol=1e-8)


def write_csv(name, columns, rows):
    with (DATA / name).open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def plot_setup():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10.3, "axes.labelsize": 10.5,
        "axes.titlesize": 12.0, "axes.titleweight": "bold", "axes.labelcolor": INK,
        "axes.edgecolor": "#9aaab4", "xtick.color": MUTED, "ytick.color": MUTED,
        "text.color": INK, "figure.facecolor": "white", "savefig.facecolor": "white",
        "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
        "legend.frameon": True, "legend.framealpha": 1, "legend.edgecolor": GRID,
    })


def polish(ax):
    ax.set_axisbelow(True)
    ax.grid(True, color=GRID, linewidth=0.65)
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.tick_params(which="both", direction="out")


def export(fig, name):
    fig.savefig(PLOTS / (name + ".pdf"), bbox_inches="tight", pad_inches=0.08)
    fig.savefig(PLOTS / (name + ".png"), dpi=185, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def plot_geometry(cell, mos, jfet):
    fig, axs = plt.subplots(1, 2, figsize=(10.8, 3.35), layout="constrained")
    half_pitch, half_mesa = cell.pitch / UM / 2, cell.mesa / UM / 2
    depth, cap, end = cell.depth / UM, cell.cap / UM, (cell.cap + cell.length) / UM
    gate_depletion = half_mesa * np.sqrt(jfet.vbi / jfet.vp(cell))
    colors = dict(drift="#f7ebbf", gate="#798795", body="#d9a4b5",
                  oxide="#6449a4", source="#53697a", channel="#e5bb5c", shield="#b77a9a")
    for ax, is_mos in zip(axs, (True, False)):
        ax.add_patch(Rectangle((-half_pitch, 0), 2 * half_pitch, 2.05,
                               color=colors["drift"]))
        trench_halves = ((-half_pitch, -half_mesa), (half_mesa, half_pitch))
        for left, right in trench_halves:
            ax.add_patch(Rectangle((left, 0), right - left, depth,
                                   color=colors["gate"], zorder=2))
            label = "G" if is_mos else r"$p^+$ gate"
            ax.text((left + right) / 2, 0.43, label, color="white",
                    va="center", ha="center", fontweight="bold")
        ax.add_patch(Rectangle((-half_mesa, 0), 2 * half_mesa, cap,
                               color=colors["source"], zorder=3))
        ax.text(0, cap / 2, r"$n^+$ source", color="white", ha="center",
                va="center", fontsize=9, zorder=4)
        if is_mos:
            oxide = mos.tox / UM
            for left, right in trench_halves:
                ax.add_patch(Rectangle((left, depth - oxide), right - left, oxide,
                                       color=colors["oxide"], lw=0, zorder=3))
            for edge in (-half_mesa - oxide, half_mesa):
                ax.add_patch(Rectangle((edge, 0), oxide, depth,
                                       color=colors["oxide"], lw=0, zorder=3))
            ax.add_patch(Rectangle((-half_mesa, cap), 2 * half_mesa, end - cap,
                                   color=colors["body"]))
            ax.text(0.29, 0.68, "$p$ body", ha="center", fontsize=9.4)
            ax.add_patch(Rectangle((0.45, cap), 0.25, depth - cap,
                                   color=colors["shield"], alpha=0.7))
            ax.plot([-half_mesa + 0.026] * 2, [cap, end], color=MOS, lw=2.8, zorder=5)
            ax.annotate("Inversion sheet",
                        xy=(-half_mesa + 0.026, 0.73), xytext=(-1.66, 1.05),
                        ha="center", va="top", fontsize=8.7, color="white",
                        arrowprops=dict(arrowstyle="->", color="white", lw=1.4))
            ax.annotate("Gate oxide", xy=(half_mesa + 0.024, 1.1), xytext=(1.55, 1.24),
                        ha="center", va="top", fontsize=8.7, color="white",
                        arrowprops=dict(arrowstyle="->", color="white", lw=1.4))
            ax.set_title("(a) Asymmetric trench MOSFET", loc="left")
        else:
            left_neutral = -half_mesa + gate_depletion
            for left in (-half_mesa, half_mesa - gate_depletion):
                ax.add_patch(Rectangle((left, cap), gate_depletion, end - cap,
                                       color="#f0cc89", ec="none", zorder=2.5))
            ax.add_patch(Rectangle((left_neutral, cap), -2 * left_neutral, end - cap,
                                   color="#ffef9b", ec="none", zorder=2.6))
            ax.text(0.0, 0.61, "$n$ mesa", ha="center", fontsize=9.0, zorder=5)
            ax.annotate("Neutral core", xy=(0.0, 0.96), xytext=(-1.62, 1.03),
                        ha="center", va="top", fontsize=8.7, color="white",
                        arrowprops=dict(arrowstyle="->", color=JFET, lw=1.4))
            ax.set_title("(b) Trench JFET at $V_{GS}=0$ V", loc="left")
        ax.axhline(depth, color=MUTED, lw=1, ls=(0, (3, 3)), alpha=.8, zorder=4)
        ax.text(0, 1.80, "Shared $n^-$ drift begins at 1.50 µm",
                ha="center", fontsize=9.0)
        ax.set(xlim=(-half_pitch, half_pitch), ylim=(2.05, 0), xlabel="Transverse position $x$  (µm)",
               xticks=[-2.5, -1.5, -0.7, 0, 0.7, 1.5, 2.5], yticks=[0, .5, 1, 1.5, 2])
        ax.tick_params(length=3)
        ax.set_aspect("equal", adjustable="box")
    axs[0].set_ylabel("Depth below source  (µm)")
    export(fig, "matched_unit_cells")


def plot_transport(cell, mos, jfet, series):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.7, 3.88), layout="constrained")
    rows = []
    for device, name, gate, color, style in (
        (mos, "MOSFET", 15, MOS, "-"), (mos, "MOSFET", 18, MOS, "--"),
        (jfet, "JFET", 0, JFET, "-"), (jfet, "JFET", 2, JFET, "--"),
    ):
        v = np.linspace(0, 2.0, 201)
        j = np.array([terminal_current(x, gate, device, cell, series) for x in v])
        a.plot(v, j, color=color, ls=style, lw=2.12, label=f"{name} {gate:+g} V")
        rows.extend((name, gate, vi, ji) for vi, ji in zip(v, j))
    a.axhline(250, color=MUTED, lw=0.85, ls=":")
    a.text(1.96, 273, "250 A/cm²", ha="right", fontsize=8.6, color=MUTED)
    a.set(xlabel="$V_{DS}$ (V)", ylabel="$J_D$ (A/cm²)", xlim=(0, 2), ylim=(0, None))
    a.set_title("(a) Forward output", loc="left")
    a.legend(loc="upper left", fontsize=8.6)
    transfer = []
    for device, name, stop, color in ((mos, "MOSFET", 18, MOS), (jfet, "JFET", 2.5, JFET)):
        g = np.linspace(-10.0, stop, 280)
        j = [terminal_current(0.10, gate, device, cell, series) for gate in g]
        b.plot(g, j, color=color, lw=2.1, label=name)
        threshold = mos.vt if device is mos else jfet.vt(cell)
        b.axvline(threshold, color=color, ls=":", lw=1.15)
        b.text(threshold, 0.975, f"{threshold:+.2f} V", color=color, ha="center",
               va="top", transform=b.get_xaxis_transform(), fontsize=8.6)
        transfer.extend((name, gate, 0.10, ji) for gate, ji in zip(g, j))
    b.set(xlabel="$V_{GS}$ (V)", ylabel="$J_D$ at $V_{DS}=0.10$ V (A/cm²)",
          xlim=(-10, 18), ylim=(0, 65))
    b.set_title("(b) Transfer and thresholds", loc="left")
    b.legend(loc="lower right", fontsize=8.6)
    for ax in (a, b):
        polish(ax)
    export(fig, "current_voltage")
    write_csv("output_iv.csv", ["device", "VGS_V", "VDS_V", "J_A_per_cm2"], rows)
    write_csv("transfer_iv.csv", ["device", "VGS_V", "VDS_V", "J_A_per_cm2"], transfer)


def plot_sensitivity(cell, mos, jfet, series):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.7, 3.8), layout="constrained")
    sensitivity = []
    cases = ((25, 1, "#4b8db1", "-"), (50, 1, MOS, "-"),
             (75, 1, "#62449a", "-"), (50, 2, MOS, "--"))
    for tox_nm, walls, color, style in cases:
        mu_sweep = np.arange(20, 231)
        rs = [1e3 * resistance_zero(15, replace(mos, tox=tox_nm * NM, walls=walls, mu=mu),
                                    cell, series) for mu in mu_sweep]
        a.plot(mu_sweep, rs, lw=1.9, color=color, ls=style,
               label=f"{tox_nm} nm, {walls} wall" + ("s" if walls > 1 else ""))
        sensitivity.extend(zip([tox_nm] * len(rs), [walls] * len(rs), mu_sweep, rs))
    a.axhline(1e3 * resistance_zero(0, jfet, cell, series), color=JFET, lw=1.8,
              ls=":", label="JFET at 0 V")
    a.scatter([mos.mu], [1e3 * resistance_zero(15, mos, cell, series)],
              color=MOS, marker="o", s=36, zorder=5)
    a.set(xlabel=r"MOS inversion mobility (cm$^2$/V·s)",
          ylabel=r"$R_{0,\mathrm{sp}}$ (mΩ·cm²)", xlim=(20, 230), ylim=(1.45, 8.4))
    a.set_title("(a) Oxide and inversion mobility", loc="left")
    a.legend(fontsize=8.4, loc="upper right")
    rows = []
    concentration = np.linspace(.75e16, 3.2e16, 180)
    for gate, style in ((0, "-"), (2, "--")):
        rs = [1e3 * resistance_zero(gate, replace(jfet, nd=nd), cell, series)
              for nd in concentration]
        b.plot(concentration / 1e16, rs, ls=style, color=JFET, lw=1.9,
               label=f"JFET at {gate:+g} V")
        rows.extend((nd, gate, r, replace(jfet, nd=nd).vt(cell))
                    for nd, r in zip(concentration, rs))
    b.axhline(1e3 * resistance_zero(15, mos, cell, series), color=MOS, lw=1.8,
              ls=":", label="MOSFET at +15 V")
    b.axvline(jfet.nd / 1e16, color=MUTED, ls=":", lw=0.85)
    b.scatter([jfet.nd / 1e16], [1e3 * resistance_zero(0, jfet, cell, series)],
              color=JFET, s=36, zorder=5)
    b.set(xlabel=r"JFET channel doping ($10^{16}$ cm$^{-3}$)",
          ylabel=r"$R_{0,\mathrm{sp}}$ (mΩ·cm²)", xlim=(.75, 3.2), ylim=(1.45, 8.4))
    b.set_title("(b) JFET channel doping", loc="left")
    b.legend(fontsize=8.4, loc="upper right")
    for ax in (a, b):
        polish(ax)
    export(fig, "parameter_sensitivity")
    write_csv("mos_sensitivity.csv", ["tox_nm", "wall_count", "mu_cm2_per_Vs",
                                    "R0_sp_mohm_cm2"], sensitivity)
    write_csv("jfet_sensitivity.csv", ["N_channel_per_cm3", "VGS_V",
                                     "R0_sp_mohm_cm2", "Vt_V"], rows)


def plot_blocking(cell, va, vc, vfd):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.7, 3.65), layout="constrained")
    field_rows = []
    for u, color in ((800, "#6798ae"), (1200, MOS), (1440, "#654d9d"), (va, JFET)):
        z, e = field_profile(u, cell, 401)
        x_um, e_mv = z / UM, e / 1e6
        ls = "--" if u == va else "-"
        a.plot(x_um, e_mv, color=color, ls=ls, lw=1.9, label=f"{u:,.0f} V")
        field_rows.extend((u, x, y) for x, y in zip(x_um, e_mv))
        if x_um[-1] < cell.drift / UM:
            a.plot([x_um[-1], cell.drift / UM], [0, 0], color=color, ls=ls, lw=1.2)
    a.set(xlabel="Depth into the drift layer (µm)", ylabel="Field magnitude (MV/cm)",
          xlim=(0, 12), ylim=(-.04, 2.85))
    a.set_title("(a) 1D drift electric field", loc="left")
    a.legend(title="Junction drop", fontsize=8.1, title_fontsize=8.1, loc="upper right")
    voltages = np.linspace(700, max(va, vc) * 1.025, 190)
    values = np.array([ionization(v, cell)[1] for v in voltages])
    b.plot(voltages, values, color=JFET, lw=2)
    b.axhline(1, color=MUTED, ls=":", lw=1)
    b.axvline(vfd, color=MUTED, ls="--", lw=1)
    b.scatter([va], [1], color=JFET, zorder=3, s=33)
    b.annotate(f"Full depletion\n{vfd:,.0f} V", xy=(vfd, 0.013),
               xytext=(vfd + 115, 0.16), fontsize=8.4,
               arrowprops=dict(arrowstyle="->", color=MUTED))
    b.annotate(f"Avalanche\n{va:,.0f} V", xy=(va, 1), xytext=(va - 245, 0.86),
               fontsize=8.4, arrowprops=dict(arrowstyle="->", color=JFET))
    b.set_title("(b) Impact ionization integral", loc="left")
    b.set(xlabel="Total junction drop (V)", ylabel="Ionization integral",
          xlim=(voltages[0], voltages[-1]), ylim=(0, min(1.35, values[-1] * 1.05)))
    for ax in (a, b):
        polish(ax)
    export(fig, "shared_drift_blocking")
    write_csv("drift_field.csv", ["junction_drop_V", "depth_um", "E_MV_per_cm"], field_rows)
    write_csv("ionization_integral.csv", ["junction_drop_V", "electron_integral"],
              zip(voltages, values))


def model_checks(cell, mos, jfet, series, va):
    results = {}
    full = replace(cell, mesa=cell.pitch)
    assert spreading(full) < 1e-30
    series_tail_bound = (cell.rho_d * cell.pitch
                         / (2 * np.pi**3 * cell.fill**2 * 600**2))
    series_delta = spreading(cell, 10000) - spreading(cell)
    assert 0 < series_delta < series_tail_bound
    results["spreading_delta_600_to_10000_ohm_cm2"] = series_delta
    for label, device, gate in (("MOS", mos, 15), ("JFET", jfet, 0)):
        current, integrand, limit = channel_law(gate, device, cell)
        v_test = min(1.0, 0.8 * limit)
        numerical, _ = quad(integrand, 0, v_test, epsabs=1e-10)
        error = abs(current(v_test) / numerical - 1)
        assert error < 1e-12
        assert abs(integrand(limit)) < 1e-8
        v_small = 1e-6
        r_small = v_small / terminal_current(v_small, gate, device, cell, series)
        r_zero = resistance_zero(gate, device, cell, series)
        assert abs(r_small / r_zero - 1) < 1e-6
        v_terminal = terminal_voltage(250, gate, device, cell, series)
        assert abs(terminal_current(v_terminal, gate, device, cell, series) - 250) < 1e-8
        results[f"{label}_closed_integral_quad_relative_error"] = error
        results[f"{label}_terminal_limit_relative_error"] = abs(r_small / r_zero - 1)
    assert terminal_current(0.05, 0, mos, cell, series) == 0
    assert terminal_current(0.05, jfet.vt(cell) - 1, jfet, cell, series) == 0
    for bias in (800, 1200, va):
        z, e = field_profile(bias, cell)
        assert abs(np.trapezoid(e, z) / bias - 1) < 1e-12
    ion_refine = abs(avalanche(cell, 16385) - va)
    assert ion_refine < .01
    hole, electron = ionization(va, cell)
    assert abs(hole - 1) < 1e-6 and abs(electron - 1) < 1e-8
    results["avalanche_grid_refinement_difference_V"] = ion_refine
    results["hole_boundary_integral_at_root"] = hole
    return results


def main():
    PLOTS.mkdir(exist_ok=True)
    DATA.mkdir(exist_ok=True)
    plot_setup()
    cell, mos, jfet = Cell(), MosChannel(), JfetChannel()
    parts = resistance_parts(cell)
    rs = sum(parts.values())
    vfd = Q * cell.nd * cell.drift**2 / (2 * EPS_SIC)
    va = avalanche(cell)
    ec = 2.5e6
    slope = Q * cell.nd / EPS_SIC
    vc = ec**2 / (2 * slope) if ec <= slope * cell.drift else ec * cell.drift - vfd
    checks = model_checks(cell, mos, jfet, rs, va)
    write_csv("resistance_budget.csv", ["component", "R_sp_mohm_cm2"],
              [(key, 1e3 * value) for key, value in parts.items()])
    values = {}
    j_compare = 250.0
    for label, device, gate in (("MOS15", mos, 15), ("MOS18", mos, 18),
                                ("JFET0", jfet, 0), ("JFET2", jfet, 2)):
        current, derivative, limit = channel_law(gate, device, cell)
        r0 = resistance_zero(gate, device, cell, rs)
        vds = terminal_voltage(j_compare, gate, device, cell, rs)
        values[label] = {
            "gate_V": gate, "R_channel_mohm_cm2": 1e3 / derivative(0),
            "R0_sp_mohm_cm2": 1e3 * r0, "Rsec250_sp_mohm_cm2": 1e3 * vds / j_compare,
            "VDS250_V": vds, "Rsp100_mohm_cm2":
            10 * terminal_voltage(100, gate, device, cell, rs),
            "illustrative_R_at_20A_mohm": 1e3 * vds / 20,
            "J_at_1V_A_cm2": terminal_current(1, gate, device, cell, rs),
            "intrinsic_pinch_voltage_V": limit,
        }
    # Re-evaluate Chen's published Fig. 2 sweep without changing mobilities
    # or fitting the missing structure and substrate parameters.
    chen_tcad = []
    for width, observed in ((1.3, 171), (1.9, 292)):
        chen_cell = replace(cell, mesa=width * UM, length=2.3 * UM, depth=2.8 * UM)
        chen_jfet = replace(jfet, nd=8e15)
        common = sum(resistance_parts(chen_cell).values())
        predicted = terminal_current(0.6, 1.6, chen_jfet, chen_cell, common)
        chen_tcad.append((width, observed, predicted, 100 * (predicted / observed - 1)))
    write_csv("chen_tcad_check.csv", ["opening_um", "published_J_A_cm2",
                                    "model_J_A_cm2", "model_minus_published_pct"], chen_tcad)
    neutral = cell.mesa * (1 - np.sqrt(jfet.vbi / jfet.vp(cell)))
    crossover = (Q * jfet.mu * jfet.nd * neutral
                 / (mos.cox * (15 - mos.vt)))
    derived = {
        "temperature_K": 298.15, "ni_per_cm3": NI, "Cox_F_per_cm2": mos.cox,
        "mos_phiF_V": mos.phi_f, "mos_VFB_V": mos.vfb, "mos_VT_V": mos.vt,
        "JFET_Vbi_V": jfet.vbi, "JFET_VP_V": jfet.vp(cell), "JFET_VT_V": jfet.vt(cell),
        "JFET_neutral0_um": neutral / UM,
        "JFET_neutral2_um": cell.mesa / UM * (1 - np.sqrt((jfet.vbi - 2) / jfet.vp(cell))),
        "Qinv_over_q_per_cm2": mos.cox * (15 - mos.vt) / Q,
        "JFET_nsheet_per_cm2": jfet.nd * neutral,
        "crossover_mobility_1wall_cm2_per_Vs": crossover,
        "mos_2wall_R0_mohm_cm2": 1e3 * resistance_zero(15, replace(mos, walls=2), cell, rs),
        "Rseries_mohm_cm2": rs * 1e3, "full_depletion_V": vfd,
        "common_Ec_threshold_V": vc, "common_ionization_threshold_V": va,
        "Epeak_at_1200_MV_per_cm": field_profile(1200, cell)[1][0] / 1e6,
        "Epeak_at_ionization_MV_per_cm": field_profile(va, cell)[1][0] / 1e6,
        "comparison_at_Chen_conditions_mohm_cm2":
            1e3 * terminal_voltage(215, 2.5, jfet, cell, rs) / 215,
    }
    result = {"derived": derived, "branches": values, "checks": checks,
              "Chen_Fig2": chen_tcad}
    (DATA / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    metrics = ["device_gate", *next(iter(values.values())).keys()]
    write_csv("primary_results.csv", metrics,
              [(name, *entry.values()) for name, entry in values.items()])
    plot_geometry(cell, mos, jfet)
    plot_transport(cell, mos, jfet, rs)
    plot_sensitivity(cell, mos, jfet, rs)
    plot_blocking(cell, va, vc, vfd)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

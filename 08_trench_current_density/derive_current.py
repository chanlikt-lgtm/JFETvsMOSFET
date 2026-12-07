"""First-principles current-density audit for the matched SiC stripe cells.

Python 3.10+, NumPy 2, SciPy, Matplotlib. Run: python derive_current.py
The copied companion modules supply the charge-control laws and two-region
mode solver. All computation uses centimetres, volts and amperes.
"""
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
import csv
import json

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

from run_comparison import Cell, JfetChannel, MosChannel, Q, UM, channel_law
from trench_flow import J_AVG, EXIT_UM, Outlet, Spreading, finite_volume, radial_parts

ROOT = Path(__file__).resolve().parent
PLOTS, DATA = ROOT / "figures", ROOT / "data"
MOS, JFET = "#175788", "#a14529"
INK, MUTED = "#192a36", "#536675"


@dataclass
class Device:
    name: str
    gate: float
    transport: MosChannel | JfetChannel
    modes: Spreading
    mos_outlet_um: float = EXIT_UM

    @property
    def cell(self):
        return self.modes.cell

    @cached_property
    def law(self):
        return channel_law(self.gate, self.transport, self.cell)

    @cached_property
    def fixed_mos_flow(self):
        return self.modes.match(Outlet("MOSFET", self.mos_outlet_um * UM))

    @property
    def r_substrate(self):
        return self.cell.substrate * self.cell.rho_sub

    def width(self, voltage):
        if self.name == "MOSFET":
            return self.mos_outlet_um * UM
        return self.cell.mesa * (1 - np.sqrt(
            (self.transport.vbi - self.gate + voltage) / self.transport.vp(self.cell)))

    def flow(self, voltage):
        if self.name == "MOSFET":
            return self.fixed_mos_flow
        return self.modes.match(Outlet("JFET", self.width(voltage)))

    def intrinsic_for_current(self, j):
        current, _, limit = self.law
        return brentq(lambda v: current(v) - j, 0.0, 0.999 * limit, xtol=1e-14)

    def terminal_voltage(self, intrinsic_voltage):
        flow = self.flow(intrinsic_voltage)
        current = self.law[0](intrinsic_voltage)
        return intrinsic_voltage + current * (flow.resistance + self.r_substrate)

    def intrinsic_for_terminal_voltage(self, vds):
        _, _, limit = self.law
        if vds == 0:
            return 0.0
        edge = min(vds, .999 * limit)
        return brentq(lambda v: self.terminal_voltage(v) - vds, 0.0, edge, xtol=1e-14)


def csv_file(name, columns, rows):
    with (DATA / name).open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def extract_point(device, voltage, depths):
    intrinsic, slope, _ = device.law
    j = intrinsic(voltage)
    flow = device.flow(voltage)
    res_access, res_sub = flow.resistance, device.r_substrate
    x = np.linspace(-device.cell.pitch / 2, device.cell.pitch / 2, 4001)
    jx, jz, _ = flow.drift_field(x, depths * UM)
    jx *= j / J_AVG
    jz *= j / J_AVG
    out = {
        "device": device.name, "VGS_V": device.gate,
        "JD_A_per_cm2": j, "sheet_K_A_per_cm": j * device.cell.pitch,
        "Vch_V": voltage, "Raccess_drift_mohm_cm2": res_access * 1e3,
        "Rsubstrate_mohm_cm2": res_sub * 1e3,
        "Vaccess_drift_V": j * res_access, "Vsubstrate_V": j * res_sub,
        "VDS_V": voltage + j * (res_access + res_sub), "outlet_width_um": device.width(voltage) / UM,
    }
    magnitude = np.hypot(jx, jz)
    n = device.modes.n_drift
    _, attenuation = radial_parts(device.modes.beta, depths * UM, device.cell.drift, "cosh")
    for i, depth in enumerate(depths):
        imax = np.argmax(jz[i])
        imax_mag = np.argmax(magnitude[i])
        phase = device.modes.beta[:n] * x[imax]
        harmonics = (np.sqrt(2) * j / J_AVG * attenuation[i, :n]
                     * (flow.drift[:n] * np.cos(phase) + flow.drift[n:] * np.sin(phase)))
        assert abs(j + np.sum(harmonics) - jz[i, imax]) < 1e-8
        out[f"peak_{depth:g}um"] = {
            "x_um": x[imax] / UM, "Jz_A_per_cm2": jz[i, imax],
            "Jx_at_Jz_peak_A_per_cm2": jx[i, imax],
            "magnitude_at_Jz_peak_A_per_cm2": magnitude[i, imax],
            "peak_magnitude_x_um": x[imax_mag] / UM,
            "peak_magnitude_A_per_cm2": magnitude[i, imax_mag],
            "first_three_harmonics_at_Jz_peak_A_per_cm2": harmonics[:3].tolist(),
            "higher_harmonics_at_Jz_peak_A_per_cm2": float(np.sum(harmonics[3:])),
            "Jz_corresponding_transport_gradient_V_per_cm": jz[i, imax] * device.cell.rho_d,
            "Jz_peak_over_JD": jz[i, imax] / j,
        }
    check, _ = quad(slope, 0, voltage, epsabs=5e-10)
    assert abs(check - j) < 1e-9
    assert np.max(np.abs(np.trapezoid(jz, x, axis=1) / device.cell.pitch - j)) < 1e-9
    if device.name == "JFET":
        out["JFET_source_core_width_um"] = device.width(0) / UM
        out["JFET_source_core_Jz_A_per_cm2"] = j * device.cell.pitch / device.width(0)
        out["JFET_exit_core_Jz_A_per_cm2"] = j * device.cell.pitch / device.width(voltage)
    else:
        mos = device.transport
        surface = 2 * mos.phi_f + voltage
        out["MOS_exit_sheet_density_per_cm2"] = mos.cox * (
            device.gate - mos.vfb - surface - mos.gamma * np.sqrt(surface)) / Q
    return out, (x, jz)


def limits_and_fv(devices, matched, cuts):
    cell = devices[0].cell
    outlets = [Outlet(d.name, d.width(row["Vch_V"])) for d, row in zip(devices, matched)]
    checks = []
    for step in (.025, .0125):
        x, num, r_num = finite_volume(cell, outlets, step * UM, step * UM, cuts * UM,
                                      return_resistance=True)
        for i, device in enumerate(devices):
            flow = device.flow(matched[i]["Vch_V"])
            model_res = flow.resistance
            max_rms = 0.0
            for j, depth in enumerate(cuts):
                analytical = flow.drift_field(x, [depth * UM])[1][0]
                max_rms = max(max_rms, np.sqrt(np.mean((analytical - num[j][:, i])**2)))
            checks.append({"device": device.name, "mesh_nm": step * 1e3,
                           "fv_Raccess_drift_mohm_cm2": r_num[i] * 1e3,
                           "R_difference_pct": 100 * (r_num[i] / model_res - 1),
                           "worst_cut_RMS_difference_A_per_cm2": max_rms})
    for check in checks[-2:]:
        assert abs(check["R_difference_pct"]) < 1
        assert check["worst_cut_RMS_difference_A_per_cm2"] < 1.0
    jtest = 0.01
    for device in devices:
        u = device.intrinsic_for_current(jtest)
        _, slope, _ = device.law
        numerical = device.terminal_voltage(u) / jtest
        linear = 1 / slope(0) + device.flow(0).resistance + device.r_substrate
        assert abs(numerical / linear - 1) < 2e-5
        assert device.terminal_voltage(0) == 0
    return checks


def comparison_figure(matched, equal_voltage, profiles):
    plt.rcParams.update({
        "font.family":"DejaVu Sans", "font.size":10.6, "text.color":INK,
        "axes.labelcolor":INK, "axes.edgecolor":"#8fa0ab", "xtick.color":MUTED,
        "ytick.color":MUTED, "pdf.fonttype":42,
    })
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.3), layout="constrained", sharey=True)
    for ax, title, rows, data in zip(axes, ("Same mean current density", "Same drain voltage"),
                                     (matched, equal_voltage), profiles):
        for color, result, (x, jz) in zip((MOS, JFET), rows, data):
            ax.plot(x / UM, jz[0], color=color, linewidth=2.0, label=result["device"])
            peak = result["peak_0.25um"]
            ax.plot(peak["x_um"], peak["Jz_A_per_cm2"], color=color, marker="o", ms=4)
            ax.axhline(result["JD_A_per_cm2"], color=color, lw=.75, ls=":", alpha=.65)
        ax.set_title(title, loc="left", fontweight="bold")
        conditions = ("250 A/cm² in both cells" if rows is matched else
                      "0.500 V across both cells")
        ax.text(.04, .94, conditions, transform=ax.transAxes, va="top",
                ha="left", fontsize=8.8, color=MUTED)
        ax.set(xlim=(-2.5, 2.5), ylim=(0, 1130), xlabel="Transverse position x  (µm)")
        ax.grid(color="#dfe6e9", lw=.65)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Vertical electron current density  (A/cm²)")
    axes[1].legend(loc="upper right", fontsize=9.0, frameon=False)
    for suffix in ("pdf", "png"):
        fig.savefig(PLOTS / f"equal_current_and_equal_voltage.{suffix}", dpi=195,
                    bbox_inches="tight", pad_inches=.10)
    plt.close(fig)


def main():
    PLOTS.mkdir(exist_ok=True)
    DATA.mkdir(exist_ok=True)
    cell = Cell()
    modes = Spreading(cell, 232, 1000)
    mos = MosChannel()
    jfet = JfetChannel()
    devices = (Device("MOSFET", 15, mos, modes), Device("JFET", 0, jfet, modes))
    cuts = np.array([.25, 1.5])
    rows_by_case, profiles = [], []
    for case in ("equal_current", "equal_voltage"):
        rows = []
        curves = []
        for device in devices:
            u = (device.intrinsic_for_current(J_AVG) if case == "equal_current"
                 else device.intrinsic_for_terminal_voltage(.5))
            result, curve = extract_point(device, u, cuts)
            if case == "equal_voltage":
                assert abs(result["VDS_V"] - .5) < 1e-10
            rows.append(result)
            curves.append(curve)
        rows_by_case.append(rows)
        profiles.append(curves)
    matched, equal_voltage = rows_by_case
    checks = limits_and_fv(devices, matched, cuts)
    sensitivity = []
    for width_nm in (30, 60, 120):
        other = Device("MOSFET", 15, mos, modes, width_nm / 1e3)
        u = other.intrinsic_for_terminal_voltage(.5)
        r, _ = extract_point(other, u, cuts)
        sensitivity.append((width_nm, r["Raccess_drift_mohm_cm2"], r["JD_A_per_cm2"],
                            r["peak_0.25um"]["Jz_A_per_cm2"]))
    values = {
        "Cox_F_per_cm2": mos.cox, "gamma_V_sqrt": mos.gamma, "phiF_V": mos.phi_f,
        "VFB_V": mos.vfb, "MOS_VT_V": mos.vt, "JFET_Vbi_V": jfet.vbi,
        "JFET_VP_V": jfet.vp(cell), "JFET_VT_V": jfet.vt(cell),
        "common_drift_conductivity_S_per_cm": 1 / cell.rho_d,
        "equal_current": matched, "equal_voltage": equal_voltage,
        "finite_volume_verification": checks,
        "MOS_outlet_sweep_width_nm_Rad_JD_and_peak_at_fixed_VDS": sensitivity,
    }
    (DATA / "results.json").write_text(json.dumps(values, indent=2) + "\n")
    columns = ["case", "device", "VGS_V", "VDS_V", "JD_A_per_cm2", "Vch_V",
               "Raccess_drift_mohm_cm2", "outlet_width_um", "peak_Jz_at_0p25um_A_per_cm2",
               "peak_Jz_at_1p5um_A_per_cm2"]
    csv_file("operating_points.csv", columns, [
        (case, *(r[k] for k in columns[1:-2]), r["peak_0.25um"]["Jz_A_per_cm2"],
         r["peak_1.5um"]["Jz_A_per_cm2"])
        for case, points in zip(("equal_current", "equal_voltage"), rows_by_case) for r in points
    ])
    csv_file("profile_cuts.csv", ["case", "device", "depth_into_drift_um", "x_um", "Jz_A_per_cm2"],
             [(case, label, depth, x / UM, j)
              for case, group in zip(("equal_current", "equal_voltage"), profiles)
              for label, (xs, cuts_j) in zip(("MOSFET", "JFET"), group)
              for depth, row in zip(cuts, cuts_j) for x, j in zip(xs[::8], row[::8])])
    comparison_figure(matched, equal_voltage, profiles)
    print(json.dumps(values, indent=2))


if __name__ == "__main__":
    main()

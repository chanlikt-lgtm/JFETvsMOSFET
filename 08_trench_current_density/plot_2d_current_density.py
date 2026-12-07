"""Standalone 2D current-density maps for the matched SiC trench cells.

Evaluates the package's mode-matched solution on a grid (no refitting) and
plots |J| with current streamlines for the MOSFET and JFET, at equal mean
current (250 A/cm^2) and equal drain voltage (0.5 V).

    python plot_2d_current_density.py [--depth 4] [--out figures]

Coordinates: x across the cell, y downward from the top of the access region
(mesa, 0..L, L = 0.3 µm: trench depth - cap - channel length), then into the drift layer. Region above the drift layer outside
the mesa is the trench (no current).
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from run_comparison import Cell, JfetChannel, MosChannel, UM
from trench_flow import J_AVG, Spreading
from derive_current import Device


def field(device, voltage, depth_um, nx=601, ny=401):
    cell, flow = device.cell, device.flow(voltage)
    scale = device.law[0](voltage) / J_AVG
    L = flow.model.length  # access height below the channel outlet = depth - cap - channel length
    x = np.linspace(-cell.pitch / 2, cell.pitch / 2, nx)
    y = np.linspace(0, depth_um * UM, ny)
    J = np.full((ny, nx), np.nan); S = np.full((ny, nx), np.nan)
    mesa = np.abs(x) <= cell.mesa / 2
    top = y < L
    if top.any():
        jx, jz, s = flow.access_field(x[mesa], y[top])
        J[np.ix_(top, mesa)] = np.hypot(jx, jz) * scale
        S[np.ix_(top, mesa)] = s * scale
    bot = ~top
    jx, jz, s = flow.drift_field(x, y[bot] - L)
    J[bot] = np.hypot(jx, jz) * scale
    # drift stream function is measured from x=0; shift so it is continuous with access region
    S[bot] = (s + J_AVG * cell.pitch / 2) * scale
    return x / UM, y / UM, J, S, scale * J_AVG


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--depth", type=float, default=2.5, help="plotted depth in µm")
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "figures")
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)

    cell = Cell(); modes = Spreading(cell, 232, 1000)
    devs = (Device("MOSFET", 15, MosChannel(), modes), Device("JFET", 0, JfetChannel(), modes))
    cases = [("Equal mean current, 250 A/cm²", lambda d: d.intrinsic_for_current(J_AVG)),
             ("Equal drain voltage, 0.50 V", lambda d: d.intrinsic_for_terminal_voltage(0.5))]

    norm = LogNorm(10, 2e4)
    fig, axs = plt.subplots(2, 2, figsize=(10, 7.2), sharex=True, sharey=True, constrained_layout=True)
    for r, (title, solve) in enumerate(cases):
        for c, d in enumerate(devs):
            ax = axs[r, c]
            v = solve(d)
            x, y, J, S, jd = field(d, v, a.depth)
            m = ax.pcolormesh(x, y, np.clip(J, 10, None), norm=norm, cmap="turbo", shading="auto")
            ax.contour(x, y, S, levels=np.linspace(0, jd * cell.pitch, 13)[1:-1],
                       colors="w", linewidths=0.6, alpha=0.8)
            L, h = d.modes.length / UM, cell.mesa / UM / 2
            ax.fill_between([x[0], -h], 0, L, color="0.85"); ax.fill_between([h, x[-1]], 0, L, color="0.85")
            ax.text((x[0] - h) / 2, L / 2, "trench oxide/gate", ha="center", va="center", fontsize=8, color="0.3")
            ax.axhline(L, color="k", lw=0.5, ls=":")
            k = np.unravel_index(np.nanargmax(J), J.shape)
            ax.set_title(f"{d.name}: J_D = {jd:.0f} A/cm², peak |J| = {J[k]:.2g}",
                         loc="left", fontsize=9, fontweight="bold")
            if c == 0: ax.set_ylabel(f"{title}\n\nDepth y (µm)")
            if r == 1: ax.set_xlabel("Lateral position x (µm)")
    axs[0, 0].invert_yaxis()
    fig.colorbar(m, ax=axs, label="|J| (A/cm²)", shrink=0.8)
    for ext in ("png", "pdf"):
        fig.savefig(a.out / f"current_density_2d.{ext}", dpi=200)
    print("wrote", a.out / "current_density_2d.png")


if __name__ == "__main__":
    main()

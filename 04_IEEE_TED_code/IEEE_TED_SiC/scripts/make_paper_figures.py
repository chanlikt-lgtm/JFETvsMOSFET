#!/usr/bin/env python3
"""Generate IEEE-width figures from saved electrothermal solutions only.

No semiconductor or heat solver is called. The current maps show the saved,
piecewise-constant triangle vector magnitude |Jn+Jp|. The thermal maps show the
saved nodal P1 finite-element field (Matplotlib Gouraud rendering); no spatial
filter, fitted profile, or additional interpolation grid is used. Histories are
the accepted saved time samples, connected by straight line segments. The sole
amplitude normalization is explicitly I_D(t)/I_D(0), using the cold currents in
verification/analysis_readback.json.

Example from the delivered project root::

    python scripts/make_paper_figures.py \
        --data-root simulation --out figures

Dimensions are inches. Maps have independent x/y axis scaling to fit the journal
panels; their axis labels give the physical coordinates in micrometers. Color
limits affect rendering only and never change the exported numerical data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import matplotlib.patheffects as pe
from matplotlib.colors import LogNorm, Normalize
from matplotlib.patches import Rectangle
from matplotlib.ticker import LogFormatterMathtext
import numpy as np


WIDTH = 7.16
DPI = 600
COLORS = {"mos": "#17566d", "jfet": "#a24220"}
STYLES = {"mos": "-", "jfet": (0, (4.0, 2.0))}
LABELS = {"mos": "SiC MOSFET", "jfet": "HV SiC JFET"}


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Liberation Serif", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.5,
        "axes.labelsize": 8.5,
        "axes.titlesize": 9.0,
        "axes.titleweight": "normal",
        "axes.linewidth": 0.7,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.top": False,
        "ytick.right": False,
        "legend.fontsize": 8.0,
        "legend.handlelength": 2.4,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": True,
        "path.simplify": False,
    })


def read_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as source:
        return {key: source[key] for key in source.files}


def mesh(data: dict[str, np.ndarray]) -> mtri.Triangulation:
    return mtri.Triangulation(data["x_cm"] * 1e4,
                             data["y_cm"] * 1e4, data["triangles"])


def check_total_current(data: dict[str, np.ndarray], kind: str) -> dict:
    if kind == "mos":
        jx = data["ElectronCurrent_x"] + data["HoleCurrent_x"]
        jy = data["ElectronCurrent_y"] + data["HoleCurrent_y"]
    else:
        jx = data["Jnx"] + data["Jpx"]
        jy = data["Jny"] + data["Jpy"]
    reconstructed = np.hypot(jx, jy)
    np.testing.assert_allclose(data["J_A_cm2"], reconstructed,
                               rtol=2e-12, atol=1e-12)
    if not np.all(np.isfinite(reconstructed)) or np.any(reconstructed <= 0):
        raise ValueError(f"Nonpositive or nonfinite total current in {kind}")
    return {
        "minimum_A_cm2": float(reconstructed.min()),
        "maximum_A_cm2": float(reconstructed.max()),
        "triangles_below_color_limit": int(np.count_nonzero(reconstructed < 1.0)),
        "triangles_above_color_limit": int(np.count_nonzero(reconstructed > 1e5)),
    }


def draw_geometry(ax, kind: str, annotate: bool = True) -> None:
    """Doping boundaries and top contacts from the delivered solver geometry."""
    line = dict(color="#202020", lw=0.7, zorder=4)
    if kind == "mos":
        # P-body: x <= 3 um and y <= 1 um. Source: .3 <= x <= 2.8,
        # y <= .2 um. Gate oxide: 2.7 <= x <= 5, -.05 <= y <= 0.
        ax.plot([0, 3, 3], [1, 1, 0], **line)
        ax.plot([.3, .3, 2.8, 2.8], [0, .2, .2, 0], **line)
        if annotate:
            ax.add_patch(Rectangle((2.7, -.05), 2.3, .05,
                                  facecolor="#d6d6d6", edgecolor="#202020",
                                  lw=.6, clip_on=False, zorder=5))
            ax.plot([.3, 2.65], [-.10, -.10], color="#202020", lw=1.8,
                    solid_capstyle="butt", clip_on=False, zorder=5)
            ax.plot([2.7, 5.0], [-.10, -.10], color="#202020", lw=1.8,
                    solid_capstyle="butt", clip_on=False, zorder=5)
            ax.text(1.45, -.20, "Source / body", ha="center", va="bottom",
                    fontsize=7.5, clip_on=False)
            ax.text(3.85, -.20, "Gate", ha="center", va="bottom",
                    fontsize=7.5, clip_on=False)
    else:
        ax.plot([0, 1, 1], [4, 4, 0], **line)
        ax.plot([2.2, 2.2, 3.2], [0, 4, 4], **line)
        ax.plot([1, 2.2], [2.8, 2.8], color="#202020", lw=.7,
                ls=(0, (3, 2)), zorder=4)
        if annotate:
            ax.plot([1, 2.2], [-.22, -.22], color="#202020", lw=1.8,
                    solid_capstyle="butt", clip_on=False, zorder=5)
            ax.text(1.6, -.48, "Internal source", ha="center", va="bottom",
                    fontsize=7.5, clip_on=False)
            for x in [.47, 2.73]:
                ax.text(x, 1.25, r"$p^+$ gate", ha="center", va="center",
                        fontsize=7.5, color="black", zorder=6,
                        bbox={"facecolor": "white", "alpha": .86,
                              "edgecolor": "none", "pad": 1.0})


def set_map_axes(ax, kind: str, depth: float) -> None:
    width = 5.0 if kind == "mos" else 3.2
    ax.set_xlim(0, width)
    ax.set_ylim(depth, 0)
    ax.set_xlabel(r"$x$ ($\mu$m)", labelpad=2.0)
    ax.set_ylabel(r"$y$ ($\mu$m)", labelpad=2.0)
    ax.set_xticks(np.arange(0, 5.1, 1) if kind == "mos"
                 else np.arange(0, 3.01, .5))
    ax.tick_params(pad=2.5)
    if depth == 6:
        ax.set_yticks(np.arange(0, 6.1, 1))
    elif depth == 14.3:
        ax.set_yticks(np.arange(0, 14.1, 2))
    else:
        ax.set_yticks(np.arange(0, 30.1, 5))


def save_pair(fig, out: Path, name: str, title: str) -> None:
    # No bbox_inches='tight': preserve the requested physical canvas dimensions.
    fig.savefig(out / f"{name}.pdf", dpi=DPI,
                metadata={"Title": title, "Creator": "make_paper_figures.py"})
    fig.savefig(out / f"{name}.png", dpi=DPI)
    plt.close(fig)


def current_figure(electrical: dict, out: Path) -> None:
    fig = plt.figure(figsize=(WIDTH, 2.85))
    axes = [fig.add_axes([.074, .175, .361, .655]),
            fig.add_axes([.514, .175, .361, .655])]
    cmap = matplotlib.colormaps["cividis"].copy()
    cmap.set_under("#001728")
    cmap.set_over("#fff5ad")
    norm = LogNorm(vmin=1, vmax=1e5, clip=False)
    for ax, kind, panel in zip(axes, ("mos", "jfet"), ("a", "b")):
        data = electrical[kind]
        im = ax.tripcolor(mesh(data), facecolors=data["J_A_cm2"],
                          norm=norm, cmap=cmap, shading="flat", rasterized=True,
                          edgecolors="none", antialiased=False)
        set_map_axes(ax, kind, 6 if kind == "mos" else 14.3)
        draw_geometry(ax, kind, annotate=True)
        ax.set_title(f"({panel}) {LABELS[kind]}", loc="left", pad=25)
    cax = fig.add_axes([.903, .175, .017, .655])
    cb = fig.colorbar(im, cax=cax, extend="both", extendfrac=.045,
                      ticks=np.logspace(0, 5, 6),
                      format=LogFormatterMathtext())
    cb.minorticks_off()
    cb.ax.tick_params(pad=2.3, labelsize=8, length=2.2)
    cb.set_label(r"$|\mathbf{J}_n+\mathbf{J}_p|$ (A/cm$^2$)",
                 fontsize=8.5, labelpad=5)
    save_pair(fig, out, "current_density", "Current density at 4 microseconds")


def thermal_history_figure(thermal: dict, histories: dict, initial: dict,
                          analysis: dict, out: Path) -> dict:
    fig = plt.figure(figsize=(WIDTH, 4.15))
    top_axes = [fig.add_axes([.074, .575, .361, .350]),
                fig.add_axes([.514, .575, .361, .350])]
    bottom_axes = [fig.add_axes([.074, .112, .361, .310]),
                   fig.add_axes([.514, .112, .361, .310])]
    norm = Normalize(vmin=300, vmax=1300, clip=False)
    peaks = {}
    for ax, kind, panel in zip(top_axes, ("mos", "jfet"), ("a", "b")):
        data = thermal[kind]
        temperature = data["temperature_K"]
        im = ax.tripcolor(mesh(data), temperature, norm=norm, cmap="inferno",
                          shading="gouraud", rasterized=True, edgecolors="none")
        set_map_axes(ax, kind, 30)
        draw_geometry(ax, kind, annotate=False)
        ax.set_title(f"({panel}) {LABELS[kind]}", loc="left", pad=4)
        k = int(np.argmax(temperature))
        xp = float(data["x_cm"][k] * 1e4)
        yp = float(data["y_cm"][k] * 1e4)
        marker, = ax.plot(xp, yp, "+", color="white", ms=5.5, mew=.9,
                          zorder=7, clip_on=False)
        marker.set_path_effects([pe.Stroke(linewidth=2.2, foreground="black"),
                                 pe.Normal()])
        ax.text(.03, .045, rf"$T_{{\mathrm{{max}}}}={temperature[k]:.1f}$ K",
                transform=ax.transAxes, ha="left", va="bottom", fontsize=8,
                color="white", zorder=6,
                bbox={"facecolor": "black", "alpha": .45,
                      "edgecolor": "none", "pad": 1.5})
        peaks[kind] = {"maximum_K": float(temperature[k]),
                       "node_x_um": xp, "node_y_um": yp}
    cax = fig.add_axes([.903, .575, .017, .350])
    cb = fig.colorbar(im, cax=cax, ticks=np.arange(300, 1301, 200))
    cb.ax.tick_params(pad=2.3, labelsize=8, length=2.2)
    cb.set_label(r"$T$ (K)", fontsize=8.5, labelpad=5)

    normalizations = {}
    for kind in ("mos", "jfet"):
        records = histories[kind]
        case = analysis["cases"][f"{kind}_dt010"]
        cold_current = float(case["cold_initial_current_A_per_cm"])
        times = np.r_[0.0, [row["time_s"] * 1e6 for row in records]]
        currents = np.r_[cold_current, [row["current_A_cm"] for row in records]]
        temperatures = np.r_[float(initial[kind]["temperature_K"].max()),
                             [row["Tmax_K"] for row in records]]
        if not np.all(np.diff(times) > 0) or not np.isclose(times[-1], 4):
            raise ValueError(f"Invalid saved times for {kind}")
        ratio = currents / cold_current
        bottom_axes[0].plot(times, ratio, color=COLORS[kind],
                            ls=STYLES[kind], lw=1.0, label=LABELS[kind])
        bottom_axes[1].plot(times, temperatures, color=COLORS[kind],
                            ls=STYLES[kind], lw=1.0, label=LABELS[kind])
        normalizations[kind] = {
            "cold_current_A_per_cm": cold_current,
            "current_normalization_source": "verification/analysis_readback.json",
            "final_normalized_current": float(ratio[-1]),
            "cold_temperature_K": float(temperatures[0]),
            "number_of_saved_time_points_including_cold_start": len(times),
        }

    bottom_axes[0].set_title("(c) Normalized drain current", loc="left", pad=4)
    bottom_axes[0].set_ylabel(r"$I_D(t)/I_D(0)$", labelpad=3)
    bottom_axes[0].set_ylim(0, 1.04)
    bottom_axes[0].set_yticks(np.arange(0, 1.01, .2))
    bottom_axes[0].legend(loc="upper right", frameon=False,
                           borderaxespad=.25, labelspacing=.35)
    bottom_axes[1].set_title("(d) Peak lattice temperature", loc="left", pad=4)
    bottom_axes[1].set_ylabel(r"$T_{\mathrm{max}}$ (K)", labelpad=3)
    bottom_axes[1].set_ylim(280, 1320)
    bottom_axes[1].set_yticks(np.arange(300, 1301, 200))
    for ax in bottom_axes:
        ax.set_xlim(0, 4)
        ax.set_xticks(np.arange(0, 4.01, 1))
        ax.set_xlabel(r"Time ($\mu$s)", labelpad=2)
        ax.grid(which="major", lw=.35, color="#d6d6d6", zorder=0)
        ax.tick_params(pad=2.5)
        ax.spines[["top", "right"]].set_visible(False)
    save_pair(fig, out, "thermal_history", "Temperature and normalized current history")
    return {"thermal_peaks": peaks, "normalizations": normalizations}


def resolve_default_data_root() -> Path:
    script = Path(__file__).resolve()
    candidates = [script.parents[1] / "simulation",
                  script.parents[1] / "output" / "SiC_Figure8_from_first_principles",
                  script.parents[1] / "SiC_Figure8_from_first_principles",
                  Path.cwd() / "SiC_Figure8_from_first_principles",
                  Path.cwd()]
    return next((p for p in candidates
                 if (p / "data" / "mos_dt010").is_dir()), candidates[0])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=resolve_default_data_root(),
                        help="Root containing data/ and verification/ (read-only)")
    parser.add_argument("--out", type=Path, default=Path("figures"))
    args = parser.parse_args()
    root = args.data_root.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    configure_style()
    inputs = [root / "verification" / "analysis_readback.json"]
    analysis = json.loads(inputs[0].read_text())
    electrical, thermal, initial, histories = {}, {}, {}, {}
    checks = {}
    for kind in ("mos", "jfet"):
        directory = root / "data" / f"{kind}_dt010"
        paths = [directory / name for name in ["fields_4us.npz",
                 "thermal_domain_4us.npz", "initial_fields.npz", "history.json"]]
        inputs.extend(paths)
        electrical[kind] = read_npz(paths[0])
        thermal[kind] = read_npz(paths[1])
        initial[kind] = read_npz(paths[2])
        histories[kind] = json.loads(paths[3].read_text())
        checks[kind] = check_total_current(electrical[kind], kind)
    current_figure(electrical, out)
    thermal_checks = thermal_history_figure(thermal, histories, initial, analysis, out)
    manifest = {
        "input_root": str(root),
        "input_sha256": {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in inputs},
        "figure_dimensions_in": {"current_density": [WIDTH, 2.85],
                                  "thermal_history": [WIDTH, 4.15]},
        "png_dpi": DPI,
        "current_color_limits_A_cm2": [1, 100000],
        "temperature_color_limits_K": [300, 1300],
        "current_rendering": "Saved piecewise-constant triangle |Jn+Jp|; no smoothing",
        "temperature_rendering": "Saved nodal P1 finite-element field; Gouraud rendering",
        "map_axes": "Independent x/y display scaling; physical coordinates in micrometers",
        "current_checks": checks,
        **thermal_checks,
    }
    (out / "figure_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"output": str(out), "figures": ["current_density", "thermal_history"],
                      "normalizations": thermal_checks["normalizations"]}, indent=2))


if __name__ == "__main__":
    main()

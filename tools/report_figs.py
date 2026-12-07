"""Make the comparison figures for the Fig. 8 report."""
import sys, csv, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

A = Path(sys.argv[1])   # fig8 package run dir (rerun/base)
B = Path(sys.argv[2])   # salvaged data dir
OUT = Path(sys.argv[3]); OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.bbox": "tight", "pdf.fonttype": 42})
C_PAPER, C_A, C_B = "#444444", "#0b6e8f", "#c2571a"
stats = {}

# --- Temperature maps of the fig8 package (MOS, JFET) ---
fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"wspace": 0.45})
for ax, dev, title in zip(axs, ["mos", "jfet"], ["SiC MOSFET", "HV SiC JFET"]):
    F = np.load(A / f"{dev}_fields.npz")
    T = F["temperature_K"] - 273.15
    x, y = F["x"], F["thermal_y"]
    k = np.unravel_index(np.argmax(T), T.shape)
    stats[f"A_{dev}_hotspot_um"] = [float(x[k[1]]), float(y[k[0]])]
    stats[f"A_{dev}_Tmax_C"] = float(T.max())
    ymask = y <= 30
    m = ax.pcolormesh(x, y[ymask], T[ymask], cmap="inferno", shading="auto")
    ax.plot(x[k[1]], y[k[0]], "c+", ms=12, mew=2)
    ax.invert_yaxis(); ax.set_title(f"{title}: peak {T.max():.0f} °C", loc="left", fontweight="bold")
    ax.set_xlabel("Lateral position (µm)"); ax.set_ylabel("Depth (µm)")
    fig.colorbar(m, ax=ax, label="Lattice temperature (°C)")
fig.savefig(OUT / "A_temperature_4us.pdf"); fig.savefig(OUT / "A_temperature_4us.png", dpi=200); plt.close(fig)

# --- Pulse histories ---
tA = np.genfromtxt(A / "transient.csv", delimiter=",", names=True)
hm = np.genfromtxt(B / "mos_dt010/history.csv", delimiter=",", names=True)
hj = np.genfromtxt(B / "jfet_dt010/history.csv", delimiter=",", names=True)
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
ax = axs[0]
ax.plot(tA["t_us"], tA["mos_jdrain"] / tA["mos_jdrain"][0], c=C_A, lw=2, label="fig8 package, MOSFET")
ax.plot(tA["t_us"], tA["jfet_jdrain"] / tA["jfet_jdrain"][0], c=C_A, lw=2, ls="--", label="fig8 package, cascode")
ax.plot(hm["time_s"] * 1e6, hm["average_current_density_A_cm2"] / hm["average_current_density_A_cm2"][0], c=C_B, lw=2, label="salvaged, MOSFET")
ax.plot(hj["time_s"] * 1e6, hj["average_current_density_A_cm2"] / hj["average_current_density_A_cm2"][0], c=C_B, lw=2, ls="--", label="salvaged, JFET")
ax.scatter([4, 4], [52 / 122, 37 / 102], c=C_PAPER, marker="s", zorder=5, label="paper Fig. 7 at 4 µs ÷ its peak")
ax.set_xlabel("Short-circuit time (µs)"); ax.set_ylabel("Current ÷ initial current"); ax.set_ylim(0, 1.05)
ax.legend(fontsize=7.5, frameon=False); ax.set_title("Current fall-off", loc="left", fontweight="bold")
ax = axs[1]
ax.plot(tA["t_us"], tA["mos_thermal_peak_K"] - 273.15, c=C_A, lw=2, label="fig8 package, MOSFET")
ax.plot(tA["t_us"], tA["jfet_thermal_peak_K"] - 273.15, c=C_A, lw=2, ls="--", label="fig8 package, JFET")
ax.plot(hm["time_s"] * 1e6, hm["Tmax_K"] - 273.15, c=C_B, lw=2, label="salvaged, MOSFET")
ax.plot(hj["time_s"] * 1e6, hj["Tmax_K"] - 273.15, c=C_B, lw=2, ls="--", label="salvaged, JFET")
ax.scatter([4, 4], [1087, 710], c=C_PAPER, marker="s", zorder=5, label="paper Fig. 9 scale top")
ax.set_xlabel("Short-circuit time (µs)"); ax.set_ylabel("Peak lattice temperature (°C)")
ax.legend(fontsize=7.5, frameon=False); ax.set_title("Hot-spot temperature", loc="left", fontweight="bold")
fig.savefig(OUT / "histories.pdf"); fig.savefig(OUT / "histories.png", dpi=200); plt.close(fig)

# --- Key-value comparison bars ---
sm = json.load(open(B / "mos_dt010/summary.json")); sj = json.load(open(B / "jfet_dt010/summary.json"))
TA = [tA["mos_thermal_peak_K"][-1] - 273.15, tA["jfet_thermal_peak_K"][-1] - 273.15]
TB = [hm["Tmax_K"][-1] - 273.15, hj["Tmax_K"][-1] - 273.15]
rA = tA["jfet_jdrain"][-1] / tA["mos_jdrain"][-1]
rB = hj["average_current_density_A_cm2"][-1] / hm["average_current_density_A_cm2"][-1]
stats.update(TA=TA, TB=TB, ratioA=float(rA), ratioB=float(rB))
fig, axs = plt.subplots(1, 3, figsize=(10, 3.4))
lab = ["Paper", "fig8\npackage", "Salvaged"]; cols = [C_PAPER, C_A, C_B]
axs[0].bar(lab, [1087, TA[0], TB[0]], color=cols); axs[0].set_title("MOSFET hot spot (°C)", loc="left", fontweight="bold")
axs[1].bar(lab, [710, TA[1], TB[1]], color=cols); axs[1].set_title("JFET hot spot (°C)", loc="left", fontweight="bold")
axs[2].bar(lab, [37 / 52, rA, rB], color=cols); axs[2].axhline(1, c="k", lw=0.8, ls=":")
axs[2].set_title("JFET ÷ MOSFET current", loc="left", fontweight="bold")
for ax in axs:
    for p in ax.patches:
        v = p.get_height(); ax.annotate(f"{v:.2f}" if v < 5 else f"{v:.0f}", (p.get_x() + p.get_width() / 2, v),
                                       ha="center", va="bottom", fontsize=9)
fig.savefig(OUT / "key_values.pdf"); fig.savefig(OUT / "key_values.png", dpi=200); plt.close(fig)
json.dump(stats, open(OUT / "stats.json", "w"), indent=1)
print(json.dumps(stats, indent=1))

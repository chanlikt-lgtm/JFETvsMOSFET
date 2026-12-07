# Figure 8: SiC short-circuit current-density reconstruction

This package accompanies the detailed derivation of Figure 8 in R. Wu et al.,
*Measurement and simulation of short circuit current sharing under parallel
connection: SiC MOSFETs and SiC Cascode JFETs*, **Microelectronics Reliability**
126 (2021), 114271, DOI: https://doi.org/10.1016/j.microrel.2021.114271.

The figure is on page 6 of the supplied PDF. Its conditions are a 400 V DC
link, 20 V external gate drive, and a snapshot 4 microseconds into the short
circuit. The current legend spans 1 to 100,000 A/cm². This is a spatial,
electrothermal problem, not the transfer-curve/ZTC figure from the earlier ZIP.

## What was actually solved

- Nonlinear 2-D Poisson plus **both** electron and hole continuity equations.
- Scharfetter–Gummel finite-volume current fluxes in DEVSIM 2.12.0.
- Explicit gate oxide for the MOSFET and junction gates for the JFET.
- The same bulk SiC carrier statistics, mobility, and velocity-saturation
  parameters in the two devices; a separately specified MOS surface mobility.
- Spatial lattice heat flow using triangular finite elements, nonlinear
  conductivity and heat capacity, and conservative electrical edge power.
- Quasi-static electrical updates throughout a four-microsecond heat pulse.
- Cascode source-node current balance with an explicitly assumed LV silicon
  MOSFET resistance. Its internal voltage is solved; +20 V is **not** applied
  to the JFET p-n gate.

The source paper omits the full device geometries, JFET neck doping, transport
model calibration, thermal stack, and low-voltage silicon MOSFET model.
Those omissions prevent unique quantitative reproduction of its SILVACO
result. This package is an independently specified numerical reconstruction,
not the authors' original input deck and not an ab initio collision-integral
calculation. It does not contain an invented spatial map for the LV silicon
die: that die is represented in the circuit by a stated resistor.

## Reading order

The completed finer runs give **0.889637 A/cm and 1268.76 K (995.61 °C)**
for the MOSFET, and **0.746633 A/cm and 1232.37 K (959.22 °C)** for the
JFET at 4 µs. These currents are per out-of-plane stripe width. Mean cell
current densities are 1779.27 and 2333.23 A/cm². Local reconstructed peaks
are 5.678e6 and 1.198e4 A/cm²; the MOS peak is sensitive to the surface
mesh and classical carrier statistics.

Reducing the maximum heat step from 0.2 to 0.1 µs changes peak temperatures
by −5.01 K and −6.45 K and final currents by +0.65% and +0.78%. The selected
model resolves the two conducting paths but does **not** reproduce the source
Figure 9 temperature separation. Its colorbar upper labels are 1087 °C and
710 °C. The report states this mismatch and separates numerical convergence
from physical parameter uncertainty.

1. `report/SiC_Figure8_Derivation.pdf` contains the full physical derivation,
   exact published parameter table, numerical method, assumptions, and results.
2. `figures/figure8_current_density.png` and its vector PDF show the solved
   current-density fields. Other figures show temperature and pulse histories.
3. `MOS_MODEL_NOTES.md` and `JFET_MODEL_NOTES.md` describe the implemented
   geometry, material laws, contacts, and numerical limitations.
4. `data/` contains pulse histories and numerical field arrays. `verification/`
   contains mesh, time-step, current, and energy checks.
5. `code/` contains the executable solvers and plot generator. `checkpoints/`
   contains converged cold states so heating can be rerun without repeating the
   complete electrical voltage ramp.

## Reproduce the calculation

The recorded environment is Python 3.12, NumPy 2.3.5, SciPy 1.17.0,
Matplotlib 3.10.8, and DEVSIM 2.12.0, on Linux. Start in this package directory.

```bash
python -m pip install -r requirements.txt
```

DEVSIM requires a compatible BLAS/LAPACK library. On the tested Linux system,
the scripts select `/usr/lib/x86_64-linux-gnu/liblapack.so.3` and `libblas.so.3`.
If your libraries are elsewhere, set `DEVSIM_MATH_LIBS` before running Python.
The official installation guidance is https://devsim.net/gettingstarted.html.

Run the finer time-step cases from the supplied cold checkpoints:

```bash
python code/run_electrothermal.py mos --checkpoint checkpoints/mos_common_400V_checkpoint.npz --dt-us 0.1 --out data/mos_rerun
python code/run_electrothermal.py jfet --checkpoint checkpoints/jfet_400V_corrected.npz --dt-us 0.1 --out data/jfet_rerun
python code/plot_results.py --mos data/mos_rerun --jfet data/jfet_rerun --out figures/rerun
```

The two heating runs may be performed independently. To regenerate the cold
states as well, omit `--checkpoint` and explicitly select the production
electrical meshes:

```bash
python code/run_electrothermal.py mos --mesh-scale 2.0 --dt-us 0.1 --out data/mos_from_equilibrium
python code/run_electrothermal.py jfet --mesh-scale 1.0 --dt-us 0.1 --out data/jfet_from_equilibrium
```

The MOS mesh parameter multiplies spacings, whereas the JFET parameter divides
them. They are separate mesh controls, not a common physical parameter. Voltage
continuation from equilibrium takes longer than restoring a converged state.

Check the thermal solver independently of the semiconductor calculation:

```bash
python code/thermal_fem.py
python code/verify_thermal_diffusion.py --output verification/thermal_diffusion_rerun.json
```

The first test compares uniform heating with exact enthalpy accumulation. The
second compares conduction with an analytic decaying cosine mode and checks
the integrated energy balance under joint mesh/time refinement.

## Data conventions

To regenerate the numerical summary and report results from the four supplied
cases, run the following in the package root:

```bash
python code/analyze_results.py
python code/build_results_section.py
cd report
tectonic SiC_Figure8_Derivation.tex
```

The last command requires the separate Tectonic LaTeX compiler; it is not
needed to run the simulations or view the supplied PDF. Plots include a detail
view beyond the original color-scale ceiling and separate JFET electron/hole
maps. The latter exposes local hole currents in hot p+ gates, which are
sensitive to the reduced nonisothermal transport/contact model. Their
integrated heat is negligible compared with the main SiC heat source.

All device calculations use **cm, s, V, A, K**. Number densities are in cm⁻³,
current densities in A/cm², and heat sources in W/cm³. Terminal currents are
**A per cm of out-of-plane stripe width**, and energies are J/cm. The paper
does not give the active area/width scaling needed to predict its whole-die
current in amperes. Mean cell current density is terminal current per stripe
width divided by the modeled lateral cell width.

`fields_4us.npz` stores mesh nodes, triangles, potential, carrier densities,
temperature, reconstructed element current vectors, and conservative element
heating. `thermal_domain_4us.npz` includes the added thermal substrate. The
bottom boundary is at **total depth y = 80 µm**, rather than 80 µm below the
electrical domain. Plotting routines convert centimetres to micrometres.

Read the arrays in Python without any DEVSIM installation:

```python
import numpy as np
with np.load("data/mos_dt010/fields_4us.npz") as fields:
    x_um = fields["x_cm"] * 1e4
    y_um = fields["y_cm"] * 1e4
    triangles = fields["triangles"]
    J_A_cm2 = fields["J_A_cm2"]
    T_K = fields["temperature_K"]
```

The current vector is the **total conduction current**. Switching displacement
current is outside the executed quasi-static electrical approximation.
Logarithmic color limits are display limits, not automatically the maximum or
minimum values of the numerical field.

In each history row, `stored_J_cm` is the **enthalpy increase in that one
time step**. Sum it over rows to obtain total accumulated heat.
`power_W_cm` is the beginning-of-step electrical heat source used in the
lagged thermal update; `electrical_power_end_W_cm` is the recomputed heat
at the row's final time. Only the latter should be compared with the
end-of-step terminal voltage times current. The integrated thermal check is
the sum of stored increments plus `bottom_outflow_W_cm * dt_s`, minus
`heat_input_integral_J_cm` in the last row. The conservative electrical
source is not forced to equal terminal power when contacts have different
temperatures and the reduced model omits carrier-energy terms.

## Interpretation and reproducibility limits

The pulse begins with a cold, fully on electrical state at 300 K. The gate rise,
driver impedances, switching charge transient, and turn-off are not simulated.
The local electrical model includes full dopant ionization, classical carrier
statistics, and SRH recombination with stated lifetimes. It omits Fermi–Dirac
and quantum corrections, microscopic scattering calculations, explicit
thermodiffusion/thermoelectric energy transport, avalanche, traps, tunneling,
oxide damage, and failure. The MOS inversion surface has n/Nc above unity, so
its classical statistics and nanometre-scale peak need particular caution.

The mesh/time studies quantify numerical sensitivity for the selected model.
They do not validate the unreported device parameters. A small heat-equation
energy residual verifies the implemented energy accounting; it is not proof
that the simplified local electrical heat source contains every carrier-energy
term. No currents or heat maps were renormalized to match the published plot.

`paper_and_scope.json`, `code_hashes.json`, and the verification files record
the source, parameters, and executed implementation. The modified DEVSIM helper
retains its original copyright notice; its license is in `licenses/`.

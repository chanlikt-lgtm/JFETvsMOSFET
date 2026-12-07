# Figure 8 electrothermal reconstruction

This project reconstructs the 4 μs short-circuit current-density maps for the 4H-SiC MOSFET, high-voltage 4H-SiC JFET and low-voltage Si MOSFET in Fig. 8 of Wu et al. (DOI 10.1016/j.microrel.2021.114271). The PDF explains the geometry, assumptions, equations, numerical methods and comparison with the paper.

## Run the calculation

Install the Python dependencies in a virtual environment.

    python -m pip install -r requirements.txt

Run from the extracted directory. The full mesh sweep can take several minutes.

    python fig8_run.py --output rerun/base
    python fig8_run.py --step-us 0.10 --output rerun/time_half
    python fig8_run.py --refine 1.30 --output rerun/mesh_fine
    python fig8_mesh_check.py --base rerun/base --refine 1.30 --output rerun/frozen_temperature

The plotting program can read the paper supplied with the original request to regenerate the paper-color comparison. Use an absolute path to that PDF.

    python fig8_plot.py --run rerun/base --output rerun/figures --pdf /path/to/306433539.pdf --extra-check rerun/time_half --extra-check rerun/mesh_fine --extra-check rerun/frozen_temperature

The original PDF is needed only to regenerate the digitized comparison. The supplied plots, comparison CSV and report can be read directly. Use pdflatex twice or Tectonic to compile the editable LaTeX report from this directory. The included TeX tables reflect the delivered simulation data.

## Contents

- The PDF and LaTeX source describe the Boltzmann moment derivation, the coupled Poisson and carrier transport problem, the floating-node equation and the transient heat calculation.
- The base run includes the final electrical field arrays and tables, the full sampled terminal history and conservation checks.
- The time-step and mesh runs include NPZ fields, terminal histories and validation metrics. A separate electrical refinement uses the baseline 4 μs temperature distribution throughout that snapshot solve.
- The figures folder includes current-density maps, the 4 μs line-cut comparison, the transient plot and their numerical summaries.

## Data format

The CSV fields use local coordinates in micrometres, node potential in volts, temperature in kelvin, electric field in V/cm, power source in W/cm³ and current density in A/cm². Region IDs are 0 for drift or access, 1 for the JFET n column and neck, 2 for the p-type region, 3 for the n+ source and 4 for the n+ drain. Electron and hole concentrations are stored as natural logarithms of density divided by 10^16 cm⁻³.

The NPZ fields use [depth, lateral position] indexing for 2D arrays. The coordinate vectors x and y contain cell centres. The arrays xe and ye contain cell boundaries. The electrical state concatenates the flattened potential, logarithmic electron density and logarithmic hole density arrays. The temperature grid also has a deeper substrate, with coordinates thermal_y and thermal_ye. The terminal vectors have entries in the order unused, source, drain, gate, with outward current positive. jdrain is the inward drain current density averaged over the full active pitch. In the reference cut CSV, display_floor marks color bins at or below the published low end. Within_palette identifies an approximate raster estimate.

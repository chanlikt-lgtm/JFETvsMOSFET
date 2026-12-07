# Figure 8 full audit

`SiC_Figure8_IEEE_TED_Full_Audit.pdf` is the review report. The adjacent LaTeX source and `figures/` rebuild it. `input_manifest.json` identifies the attachment, the reference PDF and the released code by SHA-256.

## Reproduce the checks

Run the commands below from this directory. Use the accepted manuscript PDF of Wu et al., *Microelectronics Reliability* 126, 114271 (2021). The public copy is linked below.

- https://wrap.warwick.ac.uk/id/eprint/159318/
- https://doi.org/10.1016/j.microrel.2021.114271

```sh
python -m pip install -r solver_release/requirements.txt
ref_pdf=/path/to/306433539.pdf
python audit_checks.py \
  --base runs/fresh_base --archived runs/archived_base \
  --mesh runs/full_mesh_130 --step runs/time_010 \
  --frozen-mesh runs/frozen_mesh_130 --frozen-extra runs/frozen_mesh_160 \
  --reference "$ref_pdf" --out regenerated
python figure7_readout.py "$ref_pdf" regenerated/figure7_readout.csv
python audit_plots.py \
  --base runs/fresh_base --reference "$ref_pdf" \
  --fig7 regenerated/figure7_readout.csv --out figures
latexmk -pdf SiC_Figure8_IEEE_TED_Full_Audit.tex
```

The scripts use the embedded rasters of the identified accepted manuscript. They require the same raster dimensions and axes as that copy. The plots in `figures/` already contain the published-curve readouts, so the report builds from the bundle independently of the reference PDF.

## Run the solver again

The `runs/` directories contain the saved field arrays, transient histories and solver checks used in the report. The field arrays include the underlying face currents. To create fresh outputs, run the released solver. One thread was used for the audit baseline to aid regression comparison.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python solver_release/fig8_run.py --output new_runs/base
python solver_release/fig8_run.py --step-us 0.10 --output new_runs/time_010
python solver_release/fig8_run.py --refine 1.30 --output new_runs/full_mesh_130
python solver_release/fig8_mesh_check.py --base new_runs/base --refine 1.30 \
  --output new_runs/frozen_mesh_130
python solver_release/fig8_mesh_check.py --base new_runs/base --refine 1.60 \
  --output new_runs/frozen_mesh_160
```

## Evidence files

| File in `data/` | Contents |
| --- | --- |
| `diagnostics.json` | Archive comparison, Gauss and current balance, hot-state Jacobians, density-of-states ratios, electric work and energy checks |
| `mesh_and_time.csv` | Endpoint results and exact fixed-window maxima for each saved run |
| `raster_registration.csv` | Shifted raster cases, sample counts, median ratios and log errors |
| `frozen_temperature_sensitivity.csv` | Doping, area and mobility re-solves at the saved 4 µs temperature |
| `figure7_readout.csv` | Raster readout of the reference current and temperature waveforms |

The published models are used through plotted figures and Table 1. Native SILVACO inputs and fields would be needed to evaluate the error in absolute peak current density.

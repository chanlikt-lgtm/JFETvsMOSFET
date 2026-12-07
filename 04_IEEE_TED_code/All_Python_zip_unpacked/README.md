# Figure 8 Python source

The four scripts reproduce the 400 V, 4 microsecond current-density reconstruction for the 4H-SiC MOSFET and cascode JFET in Wu et al., Microelectronics Reliability 126 (2021), 114271.

## Install and run

Open a terminal in the extracted folder.

    python -m pip install -r requirements.txt
    python fig8_run.py --output runs/base
    python fig8_plot.py --run runs/base --output figures

To add the published-color overlays, provide your copy of the paper PDF.

    python fig8_plot.py --run runs/base --output figures --pdf "/path/to/306433539.pdf"

The base calculation writes 4 microsecond field arrays and CSV tables, a transient history and a numerical validation summary. The plotting step writes PNG and PDF figures, a CSV of line cuts and a JSON summary.

## Numerical checks

    python fig8_run.py --step-us 0.10 --output runs/time_half
    python fig8_run.py --refine 1.30 --output runs/mesh_fine
    python fig8_mesh_check.py --base runs/base --refine 1.30 --output runs/frozen_temperature
    python fig8_plot.py --run runs/base --output figures --extra-check runs/time_half --extra-check runs/mesh_fine --extra-check runs/frozen_temperature

## Scripts

| File | Purpose |
| --- | --- |
| fig8_solver.py | Device geometry, Poisson and carrier transport, boundary conditions, nonlinear finite-volume solve and field reconstruction |
| fig8_run.py | Short-circuit pulse, floating cascode node, heat flow and numerical validation |
| fig8_plot.py | Current-density maps, transient plots, line cuts and optional paper-color digitization |
| fig8_mesh_check.py | Refined electrical solve using the base run's 4 microsecond lattice temperature field |

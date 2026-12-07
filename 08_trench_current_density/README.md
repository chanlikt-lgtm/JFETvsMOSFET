# First-principles current density in matched SiC trench cells

Run the calculation with Python 3.10+, NumPy 2, SciPy, and Matplotlib.

    python derive_current.py

The script uses the companion charge-control and periodic mode-matching solvers. It reproduces the equal-current maps' vertical peaks and solves a second operating case at 0.500 V. It also evaluates independent finite-volume and charge-integral checks.

- data/results.json contains local vectors, harmonic contributions, and the outlet-width sensitivity.
- data/operating_points.csv gives the current and bias for each case.
- data/profile_cuts.csv contains the spatial curves at both reported depths.

Compile the editable PDF source with the supplied figures.

    pdflatex -interaction=nonstopmode -halt-on-error SiC_Current_Density_First_Principles.tex
    pdflatex -interaction=nonstopmode -halt-on-error SiC_Current_Density_First_Principles.tex

Lengths are in centimetres in the calculation. Plot and table headings identify their display units.

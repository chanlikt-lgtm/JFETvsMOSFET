# SiC JFET vs MOSFET — Fig. 8 reconstruction work

Reference: R. Wu et al., Microelectronics Reliability 126 (2021) 114271 (Fig. 8/9, 400 V, 4 µs).

| Folder | Contents |
|---|---|
| `IEEE_TED_SiC.docx/.pdf` | Manuscript (pre-existing, untouched). |
| `01_fig8_package_A/` | Hand-written FV solver package (from SiC_Figure8_Source_Plots_Data.zip). `rerun/base` = rerun, `rerun/figures` = replots. MOS 1705 A/cm², 801 °C; JFET 1448 A/cm², 566 °C. |
| `02_salvaged_package_B/` | DEVSIM package recovered from the broken F: zip (no central directory). `figures/rerun` = replots. |
| `03_audit/` | Audit package (SiC_Figure8_Audit_Source_Data.zip): `regenerated/` checks, `new_runs/` five solver reruns (all match saved runs to ≤1e-6). `audit_text.txt` = extracted report text. |
| `04_IEEE_TED_code/` | IEEE_TED_All_Python_Code.zip unpacked. Simulation code byte-identical to package B. |
| `05_IEEE_TED_rerun/` | Package B data + **mos_dt020 rerun from equilibrium** (1273.77 K, 0.88385 A/cm — matches lost original). `verification/` = analysis; `paper_figures/` = rebuilt manuscript figures. |
| `06_comparison_report/` | LaTeX/PDF comparison report (copy; original stays in `Super Junction/`). |
| `07_paper_pages/` | Rendered pages of the source paper. |
| `08_trench_current_density/` | Low-bias isothermal trench-cell current density (250 A/cm² and 0.5 V cases), analytic + mode-matching model. `rerun/` reproduces the delivered data to ≤4e-8. |
| `tools/` | `salvage_zip.py`, `report_figs.py`. |

## Rerunning DEVSIM cases
The DEVSIM environment was not kept. Recreate it:

    python -m venv venv_devsim
    venv_devsim\Scripts\python -m pip install numpy==2.3.5 scipy==1.17.0 matplotlib==3.10.8 devsim==2.12.0

Then, from `05_IEEE_TED_rerun`:

    ..\venv_devsim\Scripts\python ..\04_IEEE_TED_code\IEEE_TED_SiC\simulation\code\run_electrothermal.py mos --mesh-scale 2.0 --dt-us 0.2 --out data\mos_dt020

`verification/analysis_readback.json` is a copy of `electrothermal_results.json` (no script in the zip writes it).

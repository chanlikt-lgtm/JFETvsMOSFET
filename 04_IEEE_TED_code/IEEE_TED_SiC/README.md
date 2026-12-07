# IEEE TED manuscript and reproducibility package

**Electrothermal Reconstruction of Short-Circuit Current Crowding in SiC MOSFETs and Cascode JFETs**

**Author:** Tan Chan Lik, Senior Member, IEEE  
**Affiliation:** Infineon, Kulim, Malaysia  
**Corresponding email:** Not supplied; omitted from the draft.

## Contents

| Item | Purpose |
|---|---|
| IEEE_TED_SiC.pdf | Six-page manuscript draft produced with IEEEtran journal formatting: 10-point type, US Letter, two columns. |
| IEEE_TED_SiC.doc | Legacy Word 97–2003 compatibility copy. Use the DOCX for native modern Word equation editing; legacy conversion may change pagination. |
| IEEE_TED_SiC.docx | Editable Word manuscript with native Office Math Markup Language (OMML) equations, numbered displays, tables, figures, and references. |
| IEEE_TED_SiC.tex, references.bib | Main LaTeX source and bibliography. |
| IEEEtran.cls, IEEEtran.bst | Included document class and bibliography style; their original notices are retained. |
| IEEE_TED_SiC.aux, IEEE_TED_SiC.bbl | Resolved equation/reference numbers and bibliography used by the Word conversion. |
| figures/ | Vector PDF figures for LaTeX and matching PNG figures for Word. |
| scripts/ | Figure generation and Word conversion scripts. |
| manuscript_metadata.json | Author, title, abstract, and other metadata used by the conversion workflow. |
| simulation/ | Frozen simulation code, cold checkpoints, pulse histories, field arrays, verification results, and the earlier detailed derivation. Its README documents the numerical workflow. |

The 26-page derivation under **simulation/report/** is a background technical note. It is separate from the six-page journal manuscript and is not designated as TED supplementary material.

The manuscript contains an acknowledgment describing the use of ChatGPT for text, simulation/plotting code, and numerical analysis. The figures were plotted from stored numerical solutions.

## Scientific scope

The reference is R. Wu et al., “Measurement and simulation of short circuit current sharing under parallel connection: SiC MOSFETs and SiC Cascode JFETs,” *Microelectronics Reliability*, vol. 126, Art. no. 114271, 2021, [doi:10.1016/j.microrel.2021.114271](https://doi.org/10.1016/j.microrel.2021.114271). Its Fig. 8 contains current-density maps; Fig. 9 provides the associated temperature maps.

The calculations form an independent reconstruction with stated geometry, material, contact, circuit, and thermal assumptions. They do not recover the authors’ unpublished input deck or provide exact quantitative validation of the published contours. The main manuscript reports the numerical checks, mismatches, and physical limitations.

## Build the LaTeX manuscript

Run commands from the package root. Use a LaTeX installation with the standard packages named in the source.

~~~bash
latexmk -pdf IEEE_TED_SiC.tex
~~~

Alternatively, run the bibliography sequence explicitly:

~~~bash
pdflatex IEEE_TED_SiC.tex
bibtex IEEE_TED_SiC
pdflatex IEEE_TED_SiC.tex
pdflatex IEEE_TED_SiC.tex
~~~

Tectonic is another supported route:

~~~bash
tectonic --keep-intermediates IEEE_TED_SiC.tex
~~~

Retain the resulting **.aux** and **.bbl** files for the Word build. Recompile after changing equation labels, citations, or the bibliography so that their resolved numbering remains current.

## Build the editable Word manuscript

Install Pandoc separately, and install the Python dependencies:

~~~bash
python -m pip install -r requirements-documents.txt
python scripts/build_word.py --root .
~~~

The script reads the LaTeX source, metadata, figures, and retained **.aux/.bbl** files, then writes **IEEE_TED_SiC.docx**. If you edit the title, author, affiliation, abstract, index terms, or acknowledgment, keep the corresponding entries in **manuscript_metadata.json** synchronized before rebuilding Word. Displayed equations remain editable native OMML rather than raster images. The supplied DOCX preview has seven pages, while the legacy DOC preview has nine. Word pagination can vary with fonts, application, and version; the supplied PDF records the fixed LaTeX layout. The Word file was visually reviewed through LibreOffice; that renderer displays formulas at approximately 12 points even though the DOCX stores the requested Word size properties. Microsoft Word itself was not available for a separate rendering check.

## Regenerate the manuscript figures

The paper figures use the stored primary simulation cases under **simulation/data/**. Replotting requires NumPy and Matplotlib; it does not require rerunning the semiconductor solver.

~~~bash
python -m pip install numpy matplotlib
python scripts/make_paper_figures.py --data-root simulation --out figures
~~~

Rebuild the PDF and Word documents afterward to incorporate changed figures.

## Rerun the underlying simulations

Follow **simulation/README.md** and **simulation/requirements.txt** for the DEVSIM environment, compatible BLAS/LAPACK libraries, checkpoint restoration, pulse runs, and verification commands. The supplied data preserve the frozen calculation; rerunning is optional when reviewing or rebuilding this manuscript.

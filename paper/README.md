# OpenFrugal-Dense Paper (`paper/`)

[![DOI](https://img.shields.io/badge/DOI-10.6084%2Fm9.figshare.35360122-blue)](https://doi.org/10.6084/m9.figshare.35360122)

**Published Preprint (Permanent DOI):** https://doi.org/10.6084/m9.figshare.35360122

This directory contains the publication-ready LaTeX manuscript, bibliography, and figure regeneration scripts for **`OpenFrugal-Dense v1–v6`** (through Universal Llama-3/Qwen expansion and Kaggle Tesla T4 `3.46B` VRAM + `24.98M` Chinchilla `20D` verification).

## Contents
- `openfrugal_paper.tex`: Full arXiv-formatted LaTeX manuscript (theorems, proofs, experimental tables across `8.91M–125.83M`, `650.12M–1.044B` RTX 2050 VRAM probes, Chinchilla `20.4D` horizon study, and `OpenFrugal-Dense v6` Universal Llama-3/Qwen Kaggle `0.46B–3.46B` VRAM & `24.98M` Chinchilla `20D` results, plus honest negative results and limitations).
- `references.bib`: Complete BibTeX bibliography.
- `figures/`: Vector `.pdf` and 300-DPI `.png` figures (`fig1_multiscale_compute`, `fig2_vram_ceiling`, `fig3_chinchilla_horizon`, `fig4_ablations_ratchet`, `fig5_v5_1b_and_chinchilla`, `fig6_v6_kaggle_llama_7b`).
- `make_figures.py`: Rebuilds all 6 figures directly from verified JSON artifacts in `../results/openfrugal/` and `../results/kaggle_v6/`.
- `check_latex.py`: Validates balanced braces/environments, BibTeX keys, `\ref`/`\label` links, and figure paths without requiring a local TeX binary.

## Building the PDF

### Option A: Overleaf (Zero Local Install)
Upload `openfrugal_paper.tex`, `references.bib`, and the `figures/` folder into a blank Overleaf project and compile with `pdfLaTeX`.

### Option B: Local `pdflatex` / `tectonic`
```bash
cd paper
pdflatex openfrugal_paper.tex
bibtex openfrugal_paper
pdflatex openfrugal_paper.tex
pdflatex openfrugal_paper.tex
```
Or with `tectonic`:
```bash
tectonic paper/openfrugal_paper.tex
```

# Project Memory (ML2 Coursework)

## Overview
Coursework repository for Data Mining and Machine Learning II (Labworks 1 through 4).
Managed with Python 3.10 and `uv` (`pyproject.toml`).
Authors (pair): Nguyen Tung Duong (23BA14076) and Nguyen Chi Kien (23BA14158).

## Datasets (Available Under `dataset/`)
Two complementary public datasets satisfy all requirements across TD1--TD4:

1. **Chronic Kidney Disease (CKD)** — `dataset/kidney_disease/kidney_disease.csv`
   - Source: `https://www.kaggle.com/datasets/mansoordaku/ckdisease`
   - 400 rows, 24 features (14 numeric + 10 binary categorical), binary target `classification` (`ckd`: 250, `notckd`: 150).
   - Required cleaning: defensively strip whitespace/tabs on headers and string values (handles raw Kaggle tab artifacts if re-downloaded), unify `""` and `"?"` to `NaN` (1,012 missing cells; 60.5% of rows), drop `id` (deterministic target leakage: `0..249` = `ckd`, `250..399` = `notckd`), mark physiologically impossible values (`sod < 50`, `pot > 15`) as `NaN`, impute numeric with median and categorical with mode, encode binary categoricals to `{0, 1}`.

2. **Urban Land Cover (ULC)** — `dataset/urban+land+cover/training.csv` and `dataset/urban+land+cover/testing.csv`
   - Source: `https://archive.ics.uci.edu/dataset/295/urban+land+cover`
   - 168 train + 507 test = 675 raw rows, 147 numeric multi-scale image features (`> 100` for LW2 §2), 9-class target `class`.
   - Required integration and cleaning: vertically concatenate train + test, strip trailing spaces from `class` labels, drop the 1 exact cross-file duplicate (`class = 'tree'`) to obtain 674 unique records.

## Codebase Conventions
- **Labwork-independent structure:** Each labwork (`labwork/lw1/`, `labwork/lw2/`, `labwork/lw3/`, `labwork/lw4/`) is self-contained with its own `src/`, `figures/`, `results/`, and `report/` directories. Do not place labwork logic in root `src/ml2/` (keep `src/ml2/__init__.py` as a minimal package stub for `uv_build`).
- Labwork notebooks (e.g., `labwork/lw1/src/lw1_pca.ipynb`) are self-contained and Google Colab-ready (auto-detecting local relative paths vs. Colab Drive/upload, using only pre-installed Colab libraries).
- Dependencies installed via `uv`: `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, `seaborn`, `nbformat`, `nbclient`, `ipykernel`.
- Reports are written in LaTeX using only locally installed MiKTeX base packages (`lmodern`, `amsmath`, `amssymb`, `tabularx`, `array`, `graphicx`, `xcolor`, `url`; compile offline with `pdflatex --disable-installer -interaction=nonstopmode`; avoid `geometry`, `booktabs`, `float`, `caption`, `microtype`, `hyperref`).

## Completed Milestones
- **Labwork 1 (PCA):**
  - Source code & executed notebook: `labwork/lw1/src/datasets.py`, `labwork/lw1/src/lw1_pca.ipynb`
  - Figures: `labwork/lw1/figures/fig01_*.png` through `fig08_*.png`
  - Verified metrics: `labwork/lw1/results/lw1_metrics.json`
  - Report: `labwork/lw1/report/lw1_report.tex` and compiled `labwork/lw1/report/lw1_report.pdf`

# Image-analysis effects in lattice-based TEM magnification calibration

This package accompanies the manuscript and its Supplementary Material for anonymous peer review.

## Contents

| Location | Contents |
| --- | --- |
| `p1_calibration/manuscript/` | Editable English manuscript, Supplementary Material, bibliography, and highlights |
| `p1_calibration/figures/`, `p1_calibration/tables/` | Figure panels and LaTeX tables used by the manuscript |
| `p1_calibration/results/E_review_1128/` | Derived numerical tables and the reference peak table referenced in Supplementary Sections S1–S6 |
| `p1_calibration/results/` | Additional derived inputs used by the included analysis and figure scripts |
| `p1_calibration/configs/`, `p1_calibration/experiments/`, `p1_calibration/scripts/` | Analysis settings, experiments, and figure and table generators |
| `src/jlmetro/` | Python implementation of the measurement and restoration methods |

The [reference peak table](p1_calibration/results/E_review_1128/si_derived_tables/reference_peaks_2026_12frames_anonymized.csv) contains 9,082 peaks from 12 frames. Its columns record the anonymous frame index, nominal magnification, specimen position, normalized tile centre, refined reciprocal coordinates in cycles per pixel, and full-dose quality ratio \(Q\). The `archive_row` column in the 41-frame inventory gives the row in Supplementary Table S5. Where a reduced archive table uses `seq` to join frames, that column also uses Table S5 row numbers. The 12-frame peak table uses its own zero-based `frame_index`.

Raw calibration micrographs and original certificate records are held by the data provider under its access terms. The archived CSVs provide the derived inputs for the reported results. Image-level workflows that start from the original detector counts require authorized access to those inputs.

## Build the manuscript

With a TeX Live installation that includes `latexmk` and `elsarticle`, run from the package root:

```bash
cd p1_calibration/manuscript
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex supplementary.tex
```

## Install the Python package

Use Python 3.11 or later and run this command from the package root.

```bash
python -m pip install '.[research]'
```

The optional `research` dependencies support restoration, network training, and multislice simulation. Workflows using the restricted TIFF files read a local manifest specified by `JL_METRO_RAW_MANIFEST`. The required columns are `path`, `group`, `pos`, `mag` (nominal magnification), and `seq` (Table S5 row). Relative image paths resolve from the manifest directory. Keep that manifest local to the authorized data environment.

## Regenerate tables and figures

Run the following commands from the package root to regenerate the seven main tables, Figures 1 and 4–8, and the Supplementary Material from the supplied data. The commands write to the package's `tables/`, `figures/`, and `manuscript/` directories under `p1_calibration/`.

```bash
python p1_calibration/scripts/tables_ms.py
python p1_calibration/scripts/fig1_schematic.py
python p1_calibration/scripts/fig_results_v3.py
python p1_calibration/scripts/fig7_vendor.py
python p1_calibration/scripts/build_supplementary.py
```

The manuscript builds with the supplied PDFs of Figures 2 and 3. Rebuilding Figure 2 requires the authorized TIFF input. Rebuilding Figure 3 requires a local YAML file pointed to by `JL_METRO_CERTIFICATE_READINGS`. Use top-level keys `cert25` and `cert26`, each mapping magnification keys such as `800k` to the three authorized spacing readings in nanometres. Keep that file local. The budget scripts can use the derived certificate statistics already supplied with the package.

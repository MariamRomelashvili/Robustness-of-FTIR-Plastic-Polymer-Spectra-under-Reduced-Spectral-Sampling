
# Robustness of FTIR Plastic Polymer Spectra under Reduced Spectral Sampling

 Mariam Romelashvili.

**Question.** If only some of the readings of an FTIR spectrum are kept and the rest are rebuilt by
interpolation, how large is the reconstruction error, and can six plastics (PET, HDPE, PVC, LDPE, PP, PS)
still be told apart by clustering? How few readings suffice?

**Method in one line.** Keep every n-th reading, rebuild the removed ones with a natural cubic spline, measure the
relative 2-norm error at the removed readings, take finite-difference slopes, cluster with K-means (k = 6), score with purity.


## The code in one line each

| File | What it does | Run it? |
|---|---|---|
| `final_pipeline.py` | **The final pipeline:** remove readings, rebuild with the cubic spline, measure the error, cluster the slopes with K-means, score with purity; writes the final tables and plots. | **Yes, this is the main result.** |
| `experimental_pipeline.py` | The experiments behind the final choices: K-means on spectra vs on slopes vs DBSCAN, the DBSCAN distance (EPS) sweep, comparison plots. | Optional (justifies the choices) |
| `method_comparison.py` | Side test of three interpolation methods (linear, local Lagrange, cubic spline) on six spectra. | Optional (justifies the spline) |

helper script: `code/prepare_data.py` rebuilds the 300-spectrum subset from the full dataset
(removes exact duplicate spectra, then draws 50 spectra per plastic with seed 0). It is not needed
to reproduce the results, and it needs the full dataset from the Zenodo link above, which is too
large to include (50 MB limit), so it is provided for reference and was not re-run for this submission.

## Folder structure

```
p1_np_Romelashvili_Mariam/
├── README_Romelashvili_Mariam.md          this file
├── report/                                report (.tex and .pdf) and the figures it uses
│   ├── p1_np_Romelashvili_Mariam_report.tex
│   ├── p1_np_Romelashvili_Mariam_report.pdf
│   └── results/                           figures used by the .tex (copies of results/*.png)
├── presentation/                          presentation (.tex and .pdf)
│   ├── p1_np_Romelashvili_Mariam_presentation.tex
│   ├── p1_np_Romelashvili_Mariam_presentation.pdf
│   └── results/                           figures used by the .tex (copies of results/*.png)
├── code/                                  all Python scripts
│   ├── final_pipeline.py                  the final pipeline (run this one)
│   ├── experimental_pipeline.py           the experiments behind the final choices
│   ├── method_comparison.py               linear vs local Lagrange vs cubic spline
│   └── prepare_data.py                    rebuilds the subset from the full dataset (not needed to reproduce)
├── data/
│   └── ftir_c8_subset.csv                 the 300 spectra used by every script
├── supplementary/                         empty folder for any additions
└── results/                               every table, plot and log mentioned in the report
```

## Environment

- Developed and run on Windows (PyCharm), Python 3.14.3. No GPU, no internet needed after installation.
- Packages: numpy, pandas, scipy, scikit-learn, matplotlib.
 Install them with:
  `pip install numpy pandas scipy scikit-learn matplotlib`
- Versions used: numpy 2.5.5, pandas 3.1.1, scipy 1.18.1, scikit-learn 1.9.1, matplotlib 3.11.2.
  To see your own: `python -c "import numpy, pandas, scipy, sklearn, matplotlib; print(numpy.__version__, pandas.__version__, scipy.__version__, sklearn.__version__, matplotlib.__version__)"`

## Data

- Source: https://zenodo.org/records/10736650?preview_file=FTIR-PLASTIC.zip
  1869 readings per spectrum (wavenumbers 399 to 4002 cm^-1), six plastics.
- `data/ftir_c8_subset.csv` is the subset used in the project: 50 spectra per plastic, 300 in total.
  The scripts read this file, so the full dataset is not needed to reproduce the results.


## How to run

**Important: always run the scripts with the project root folder as the working directory.**
The project root is the folder that contains `code/`, `data/` and `results/`. The scripts read `data/ftir_c8_subset.csv`
and write to `results/` relative to the working directory (`results/` is created if missing). If a script is started
from inside `code/`, it stops with `FileNotFoundError: data/ftir_c8_subset.csv`.

**From a terminal** (PowerShell or the PyCharm terminal), open the project root and run:

```
cd "<path to the project root>"
python code/final_pipeline.py           # the final pipeline (run this one)
python code/experimental_pipeline.py   # optional: the experiments
python code/method_comparison.py       # optional: interpolation methods compared
```

**From PyCharm:** open the project root as the project, then set the working directory once:
*Run > Edit Configurations > Edit configuration templates > Python > Working directory = the project root*
(for a script that already has a configuration, set the same field in that configuration).
Then run each script from the editor. All files are written to the `results/` folder in the project root.

**Showing the plots.** Each script has a switch `SHOW_PLOTS` near the top.
- `SHOW_PLOTS = True` (default): the plots open in windows at the end of the script and are also saved to `results/`.
  The script waits until the windows are closed.
- `SHOW_PLOTS = False`: nothing opens, the plots are only saved. Use this for a timed or headless run.

Each script runs on its own, in any order.

## Expected outputs (in `results/`)

| Script | Files written |
|---|---|
| `final_pipeline.py` | `final_results.csv`, `final_crosstabs.txt`, `final_cluster_labels.csv`, `final_results.png`, `final_cluster_picture.png` |
| `experimental_pipeline.py` | `experiment_kmeans_results.csv`, `experiment_kmeans_results.png`, `experiment_dbscan_eps_sweep.csv`, `experiment_dbscan_results.csv`, `experiment_variant_summary.csv`, `experiment_comparison.png`, `experiment_cluster_picture.png` |
| `method_comparison.py` | `method_comparison.csv`, `method_comparison.png` |
| `prepare_data.py` (optional, needs the full dataset) | `data/ftir_c8_subset.csv` |

Where each figure and table of the report comes from:

| Report item | File in `results/` |
|---|---|
| Figure 2, Table 2 | `method_comparison.png`, `method_comparison.csv` |
| Figure 3 | `experiment_comparison.png` |
| Figure 4 | `experiment_cluster_picture.png` |
| Figure 5, Table 3 | `final_results.png`, `final_results.csv` |
| Figure 6 | `final_cluster_picture.png` |
| Table 4 | `final_crosstabs.txt` (100% kept) |

Key numbers to check (`final_pipeline.py`, K-means on slopes; error = mean relative 2-norm error at the removed readings):

| % of readings kept | readings per spectrum | error | purity |
|---|---|---|---|
| 100 | 1869 | 0 | 0.723 |
| 50.03 | 935 | 0.00005 | 0.723 |
| 25.04 | 468 | 0.00115 | 0.723 |
| 12.57 | 235 | 0.00678 | 0.723 |
| 6.31 | 118 | 0.0210 | 0.723 |
| 3.21 | 60 | 0.0324 | 0.727 |
| 1.66 | 31 | 0.0455 | 0.643 |
| 0.86 | 16 | 0.0512 | 0.553 |

## Run time

On Intel Core i5-1334U Windows machine with the 300-spectrum subset (`SHOW_PLOTS = False`):
- `final_pipeline.py` about 63 s,
-`experimental_pipeline.py` about 11 s,
- `method_comparison.py` about 5 s.

The total is about 80 s, far below the 10-minute limit.

Only `prepare_data.py` (reading the full CSV) is slower, and it is not needed to reproduce the results.

## Reproducibility

- Every random choice has a fixed seed: the subset draw uses seed 0, K-means uses `random_state=0` (10 starts).
  DBSCAN and the interpolation methods have no randomness.
- Running a script twice gives identical tables (`.csv`, `.txt`) and printed output. Plot files look the same.
- The 2D picture of the clusters uses PCA; its positions were identical in repeated runs.

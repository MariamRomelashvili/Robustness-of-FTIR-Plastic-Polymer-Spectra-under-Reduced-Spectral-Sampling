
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


## Reproducibility

- Every random choice has a fixed seed: the subset draw uses seed 0, K-means uses `random_state=0` (10 starts).
  DBSCAN and the interpolation methods have no randomness.
- Running a script twice gives identical tables (`.csv`, `.txt`) and printed output. Plot files look the same.
- The 2D picture of the clusters uses PCA; its positions were identical in repeated runs.

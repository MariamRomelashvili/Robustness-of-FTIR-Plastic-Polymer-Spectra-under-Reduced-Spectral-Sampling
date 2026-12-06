# EXPERIMENTAL PIPELINE
# Question: if we measure only some of the readings of an FTIR spectrum and guess the
# rest, how big are the mistakes, and can we still tell the six plastics apart?
# which clustering algorithm gives the least error
# What the program does, in order:
#   1. Load 300 spectra (50 for each of 6 plastics).
#   2. For each of 8 cases (100%, 50%, 25%, 12.5%, 6.25%, 3.1%, 1.6%, 0.8% of the readings kept):
#        a. throw away the other readings,
#        b. guess them back with a cubic spline (interpolation),
#        c. measure how wrong the guesses are (error analysis),
#        d. sort the rebuilt spectra into 6 groups with K-means (clustering), twice:
#             - on the spectra themselves,
#             - on their derivatives (slope of the spectrum, by finite differences),
#        e. check how well the groups match the true plastics (purity).
#   3. Save a results table and a plot.
#   4. Repeat the clustering with DBSCAN (needs no number of groups) and compare.
# =====================================================================================
import os
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from sklearn.cluster import KMeans, DBSCAN
from sklearn.neighbors import NearestNeighbors
import matplotlib
SHOW_PLOTS = True                          # True: plots open in windows AND are saved; False: only saved (headless runs)
if not SHOW_PLOTS:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

RANDOM_SEED = 0                            # K-means starts from random guesses; fixed seed = same result every run
KEEP_EVERY_NTH = [1, 2, 4, 8, 16, 32, 64, 128]   # 1 = keep every reading (100%), 2 = every 2nd (50%), 4 = 25%, ... 128 = every 128th (about 0.8%)
os.makedirs("results", exist_ok=True)      # folder for the output files


# STEP 1: Load the data
table = pd.read_csv("data/ftir_c8_subset.csv")                       # 300 rows = 300 spectra
wavenumbers = np.array([float(c) for c in table.columns[2:]])        # the 1869 positions on the ruler (column names)
spectra = table.iloc[:, 2:].to_numpy(dtype=float)                    # the readings: 300 spectra x 1869 positions
true_plastic = table["Polymer"].to_numpy()                           # the real plastic of each spectrum (PET, HDPE, ...)
number_of_plastics = len(set(true_plastic))                          # 6
print("spectra:", spectra.shape[0], "| readings per spectrum:", spectra.shape[1],
      "| plastics:", number_of_plastics)



# STEP 2: Helper functions for interpolation and clustering
def interpolate_with_spline(keep_every_nth):
    """Keep only every n-th reading of every spectrum, then guess all the other readings
    with a natural cubic spline. Returns the rebuilt spectra, and which positions were kept / hidden."""
    kept = np.arange(0, len(wavenumbers), keep_every_nth)             # positions we keep: 0, n, 2n, ...
    if kept[-1] != len(wavenumbers) - 1:
        kept = np.append(kept, len(wavenumbers) - 1)                  # always keep the last position too
    spline = CubicSpline(wavenumbers[kept], spectra[:, kept], axis=1, bc_type="natural")   # one spline per spectrum
    rebuilt_spectra = spline(wavenumbers)                             # spline's guess at ALL positions
    hidden = np.setdiff1d(np.arange(len(wavenumbers)), kept)          # positions that were removed
    return rebuilt_spectra, kept, hidden


def normalize_each_spectrum(s):
    """Make every spectrum have average 0 and spread 1, so spectra that sit higher or lower
    overall look the same. Then K-means compares only the SHAPE (the dips)."""
    return (s - s.mean(axis=1, keepdims=True)) / s.std(axis=1, keepdims=True)


def derivative_of_each_spectrum(s):
    """Slope of every spectrum, by central finite differences:
    slope at a position = (reading after - reading before) / (distance between those two positions).
    (np.gradient does exactly this; at the two ends it uses a one-sided difference.)
    The slope ignores how high the spectrum sits and makes the dips stand out."""
    return np.gradient(s, wavenumbers, axis=1)


def cluster_purity(cluster_of_each_spectrum):
    """Score the groups: in each group, count the spectra of its most common plastic.
    Add these counts up and divide by 300. 1.0 = every group contains only one plastic."""
    correct = 0
    for group in set(cluster_of_each_spectrum):
        plastics_in_group = true_plastic[cluster_of_each_spectrum == group]
        correct += pd.Series(plastics_in_group).value_counts().iloc[0]    # size of the biggest plastic in this group
    return correct / len(cluster_of_each_spectrum)



# STEP 3: Run the experiment for all 8 cases (100% down to about 0.8% of readings kept)

results_rows = []           # one line of results per case
crosstabs = {}              # plastics vs groups, per case (to see which plastics get mixed)
crosstabs_derivative = {}   # the same, for clustering on derivatives
rebuilt_by_case = {}        # the spectra used in each case, kept for the DBSCAN part

for keep_every_nth in KEEP_EVERY_NTH:
    if keep_every_nth == 1:
        # Nothing removed: use the original spectra. This is the baseline to compare against.
        spectra_used = spectra
        kept = np.arange(len(wavenumbers))
        relative_error = 0.0
    else:
        # (a)+(b) remove readings and guess them back with the spline
        spectra_used, kept, hidden = interpolate_with_spline(keep_every_nth)

        # (c) ERROR ANALYSIS: compare guesses with the true readings, only at the removed positions
        error_vector = spectra[:, hidden] - spectra_used[:, hidden]            # true minus guess, per spectrum
        size_of_error = np.linalg.norm(error_vector, axis=1)                   # 2-norm = length of the error vector
        size_of_truth = np.linalg.norm(spectra[:, hidden], axis=1)             # 2-norm of the true removed readings
        relative_error = np.mean(size_of_error / size_of_truth)                # error as a share of the truth, averaged over 300 spectra

    rebuilt_by_case[keep_every_nth] = spectra_used

    # (d) CLUSTERING: sort the (rebuilt) spectra into 6 groups with K-means, in two ways
    kmeans = KMeans(n_clusters=number_of_plastics, n_init=10, random_state=RANDOM_SEED)
    groups_from_spectra = kmeans.fit_predict(normalize_each_spectrum(spectra_used))
    kmeans = KMeans(n_clusters=number_of_plastics, n_init=10, random_state=RANDOM_SEED)
    groups_from_slopes = kmeans.fit_predict(normalize_each_spectrum(derivative_of_each_spectrum(spectra_used)))

    # (e) SCORE: how well do the groups match the true plastics?
    results_rows.append({
        "percent_kept": round(100 * len(kept) / len(wavenumbers), 2),
        "reconstruction_error": relative_error,
        "purity_spectra": cluster_purity(groups_from_spectra),
        "purity_derivative": cluster_purity(groups_from_slopes),
    })
    crosstabs[keep_every_nth] = pd.crosstab(true_plastic, groups_from_spectra)         # rows: true plastic, columns: group
    crosstabs_derivative[keep_every_nth] = pd.crosstab(true_plastic, groups_from_slopes)


# STEP 3b: Show and save results
results = pd.DataFrame(results_rows)
results.to_csv("results/experiment_kmeans_results.csv", index=False)
print("\n", results.round(5).to_string(index=False))
print("\nK-means groups (columns) vs true plastics (rows), ORIGINAL spectra (100% kept):")
print(crosstabs[1].to_string())
print("\nK-means groups vs true plastics, 12.5% of readings kept:")
print(crosstabs[8].to_string())
print("\nGroups made from DERIVATIVES vs true plastics, ORIGINAL spectra (100% kept):")
print(crosstabs_derivative[1].to_string())



# STEP 3c: DBSCAN (a second clustering algorithm)
# DBSCAN does not need the number of groups. A spectrum starts or joins a group if at least
# MIN_NEIGHBOURS spectra lie within distance EPS of it. Spectra that fit nowhere are "noise" (label -1).
# The hard part is choosing EPS, so we try several values (a sensitivity test).

MIN_NEIGHBOURS = 5

def purity_counting_noise_as_wrong(labels):
    """Like cluster_purity, but spectra labelled as noise (-1) always count as wrong."""
    correct = 0
    for group in set(labels) - {-1}:
        correct += pd.Series(true_plastic[labels == group]).value_counts().iloc[0]
    return correct / len(labels)

features = normalize_each_spectrum(spectra)                               # original spectra, normalized
distance_to_5th_neighbour = NearestNeighbors(n_neighbors=MIN_NEIGHBOURS + 1).fit(features).kneighbors(features)[0][:, -1]
typical_distance = np.median(distance_to_5th_neighbour)                  # a natural size for EPS in this data

print("\nDBSCAN on the ORIGINAL spectra: trying several EPS values (EPS = factor x typical distance %.2f)" % typical_distance)
eps_rows = []
for factor in [0.6, 0.8, 1.0, 1.3, 1.6, 2.0, 2.5, 3.0]:
    labels = DBSCAN(eps=factor * typical_distance, min_samples=MIN_NEIGHBOURS).fit_predict(features)
    eps_rows.append({"eps_factor": factor, "groups_found": len(set(labels) - {-1}),
                     "noise_spectra": int((labels == -1).sum()), "purity": purity_counting_noise_as_wrong(labels)})
eps_table = pd.DataFrame(eps_rows)
print(eps_table.round(3).to_string(index=False))

best_factor = eps_table.sort_values("purity", ascending=False).iloc[0]["eps_factor"]   # note: chosen using the true labels
print("\nBest EPS factor (by purity, at 100%% kept): %g. Using it for every case:" % best_factor)
dbscan_rows = []
for keep_every_nth, spectra_used in rebuilt_by_case.items():
    labels = DBSCAN(eps=best_factor * typical_distance, min_samples=MIN_NEIGHBOURS).fit_predict(normalize_each_spectrum(spectra_used))
    dbscan_rows.append({"percent_kept": results.percent_kept[KEEP_EVERY_NTH.index(keep_every_nth)],
                        "groups_found": len(set(labels) - {-1}), "noise_spectra": int((labels == -1).sum()),
                        "purity": purity_counting_noise_as_wrong(labels)})
dbscan_table = pd.DataFrame(dbscan_rows)
print(dbscan_table.round(3).to_string(index=False))
eps_table.to_csv("results/experiment_dbscan_eps_sweep.csv", index=False)
dbscan_table.to_csv("results/experiment_dbscan_results.csv", index=False)



# STEP 4: Plot  (left: error vs % kept, right: purity vs % kept)
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
left.plot(results.percent_kept[1:], results.reconstruction_error[1:], "o-")   # skip 100% (its error is 0 by definition)
left.set_yscale("log")
left.set_ylabel("reconstruction error (relative 2-norm)")
right.plot(results.percent_kept, results.purity_spectra, "o-", label="clustering the spectra")
right.plot(results.percent_kept, results.purity_derivative, "s--", label="clustering the derivatives")
right.set_ylim(0, 1.05)
right.set_ylabel("K-means purity (1.0 = perfect)")
right.legend()
for axis in (left, right):
    axis.set_xscale("log", base=2)
    axis.invert_xaxis()                    # moving to the right = fewer readings kept
    axis.grid(alpha=.3)
    axis.set_xlabel("% of readings kept")
    axis.minorticks_off()
    first = 1 if axis is left else 0       # left panel has no dot at 100%
    axis.set_xticks(results.percent_kept.values[first:])                              # where the dots are
    axis.set_xticklabels([f"{100 / n:g}" for n in KEEP_EVERY_NTH[first:]])            # round labels: 100, 50, 25, 12.5, 6.25
plt.tight_layout()
plt.savefig("results/experiment_kmeans_results.png", dpi=110)
print("\nsaved results/experiment_kmeans_results.csv and results/experiment_kmeans_results.png")



# STEP 5: comparison plots and summary
variants = pd.DataFrame({
    "K-means on spectra": results.purity_spectra.values,
    "K-means on derivatives": results.purity_derivative.values,
    "DBSCAN on spectra (best EPS)": dbscan_table.purity.values,
}, index=results.percent_kept.values)

print("\nWHICH VARIANT IS BEST?  (purity at each % kept, then mean and worst case over all levels)")
print(variants.round(3).to_string())
summary = pd.DataFrame({"mean purity": variants.mean(), "worst level": variants.min()})
print("\n", summary.round(3).to_string())
print("\nBest variant by mean purity:", summary["mean purity"].idxmax())
summary.to_csv("results/experiment_variant_summary.csv")

fig, (p1, p2, p3) = plt.subplots(1, 3, figsize=(16, 4.2))
# 5a. purity of every variant against % kept
for name, style in zip(variants.columns, ["o-", "s--", "^:"]):
    p1.plot(variants.index, variants[name], style, label=name)
p1.set_xscale("log", base=2); p1.invert_xaxis(); p1.minorticks_off()
p1.set_xticks(variants.index); p1.set_xticklabels([f"{100 / n:g}" for n in KEEP_EVERY_NTH])
p1.set_ylim(0, 1.05); p1.set_xlabel("% of readings kept"); p1.set_ylabel("purity (1.0 = perfect)")
p1.set_title("Clustering variants vs readings kept"); p1.grid(alpha=.3); p1.legend(fontsize=8)

# 5b. DBSCAN: effect of the distance EPS (100% of readings kept)
p2.plot(eps_table.eps_factor, eps_table.purity, "o-", color="tab:green", label="purity")
p2.set_xlabel("EPS (factor x typical distance)"); p2.set_ylabel("purity", color="tab:green"); p2.set_ylim(0, 1.05)
twin = p2.twinx()
twin.plot(eps_table.eps_factor, eps_table.groups_found, "s--", color="tab:red", label="groups found")
twin.plot(eps_table.eps_factor, eps_table.noise_spectra / 10, "^:", color="tab:gray", label="noise spectra / 10")
twin.set_ylabel("number of groups  /  noise spectra / 10")
p2.set_title("DBSCAN: sensitivity to EPS"); p2.grid(alpha=.3)
lines = p2.get_lines() + twin.get_lines(); p2.legend(lines, [l.get_label() for l in lines], fontsize=8, loc="upper right")

# 5c. mean and worst-case purity per variant
positions = np.arange(len(summary))
p3.bar(positions - 0.2, summary["mean purity"], 0.4, label="mean over levels")
p3.bar(positions + 0.2, summary["worst level"], 0.4, label="worst level")
p3.set_xticks(positions); p3.set_xticklabels(["K-means\nspectra", "K-means\nderivatives", "DBSCAN\nspectra"])
p3.set_ylim(0, 1.05); p3.set_ylabel("purity"); p3.set_title("Which variant is best?"); p3.legend(fontsize=8)
plt.tight_layout(); plt.savefig("results/experiment_comparison.png", dpi=110)
print("saved results/experiment_comparison.png and results/experiment_variant_summary.csv")



# STEP 6: SEE THE CLUSTERS (true plastics vs K-means vs DBSCAN), 100% of readings kept
# A spectrum has 1869 numbers, so we cannot draw it as one point directly. PCA squeezes the
# 1869 numbers into 2 (the two directions in which the spectra differ most), so each spectrum
# becomes one dot on a flat picture. The three panels use the SAME dot positions and only the
# colours change: real plastics, K-means groups, DBSCAN groups (grey crosses = DBSCAN noise).

from sklearn.decomposition import PCA

dots = PCA(n_components=2).fit_transform(normalize_each_spectrum(spectra))        # 300 x 2 positions
kmeans_groups = KMeans(n_clusters=number_of_plastics, n_init=10, random_state=RANDOM_SEED).fit_predict(
    normalize_each_spectrum(derivative_of_each_spectrum(spectra)))
dbscan_groups = DBSCAN(eps=best_factor * typical_distance, min_samples=MIN_NEIGHBOURS).fit_predict(
    normalize_each_spectrum(spectra))

fig, panels = plt.subplots(1, 3, figsize=(16, 4.8))
colours = plt.get_cmap("tab10")
plastic_names = sorted(set(true_plastic))
for i, name in enumerate(plastic_names):
    mask = true_plastic == name
    panels[0].scatter(dots[mask, 0], dots[mask, 1], s=14, color=colours(i), label=name)
panels[0].set_title("True plastics"); panels[0].legend(fontsize=8)
for g in sorted(set(kmeans_groups)):
    mask = kmeans_groups == g
    panels[1].scatter(dots[mask, 0], dots[mask, 1], s=14, color=colours(g), label=f"group {g}")
panels[1].set_title("K-means groups (on derivatives), purity %.2f" % cluster_purity(kmeans_groups))
panels[1].legend(fontsize=8)
for g in sorted(set(dbscan_groups)):
    mask = dbscan_groups == g
    if g == -1:
        panels[2].scatter(dots[mask, 0], dots[mask, 1], s=18, color="gray", marker="x", label="noise")
    else:
        panels[2].scatter(dots[mask, 0], dots[mask, 1], s=14, color=colours(g), label=f"group {g}")
panels[2].set_title("DBSCAN groups (EPS factor %g), purity %.2f" % (best_factor, purity_counting_noise_as_wrong(dbscan_groups)))
panels[2].legend(fontsize=8)
for p in panels:
    p.set_xlabel("PCA direction 1"); p.set_ylabel("PCA direction 2"); p.grid(alpha=.3)
plt.tight_layout(); plt.savefig("results/experiment_cluster_picture.png", dpi=110)
print("saved results/experiment_cluster_picture.png")
if SHOW_PLOTS:
    plt.show()                             # opens all figures; the files were saved before this call
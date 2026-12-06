#FINAL PIPELINE holds the optimal derivations of the experiments
# Question: if we measure only some of the readings of an FTIR spectrum and guess the
# rest, how big are the mistakes, and can we still tell the six plastics apart?
#
# The pipeline has 4 steps:
#   1. LOAD DATA     300 spectra (50 for each of 6 plastics)
#   2. INTERPOLATE   for 100%, 50%, 25%, 12.5%, 6.25%, 3.1%, 1.6%, 0.8% of readings kept:
#                    remove the other readings, guess them back with a cubic spline,
#                    and measure the error of the guesses (only at the removed readings)
#   3. CLUSTER       take the slope of each rebuilt spectrum (finite differences),
#                    sort the 300 slope curves into 6 groups with K-means,
#                    and score the groups against the true plastics (purity)
#   4. SHOW RESULTS  tables, the group of every spectrum, and plots
# =====================================================================================
import os
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import matplotlib
SHOW_PLOTS = True                          # True: plots open in windows AND are saved; False: only saved (headless runs)
if not SHOW_PLOTS:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

RANDOM_SEED = 0                            # K-means starts from random guesses; fixed seed = same result every run
KEEP_EVERY_NTH = [1, 2, 4, 8, 16, 32, 64, 128]   # 1 = keep all (100%), 2 = every 2nd (50%), 4 = 25%, ... 128 = every 128th (about 0.8%)
os.makedirs("results", exist_ok=True)


# Step 1: Load data
table = pd.read_csv("data/ftir_c8_subset.csv")                    # 300 rows = 300 spectra
wavenumbers = np.array([float(c) for c in table.columns[2:]])     # the 1869 positions (column names)
spectra = table.iloc[:, 2:].to_numpy(dtype=float)                 # readings: 300 spectra x 1869 positions
true_plastic = table["Polymer"].to_numpy()                        # real plastic of each spectrum
number_of_plastics = len(set(true_plastic))                       # 6
print("spectra:", spectra.shape[0], "| readings per spectrum:", spectra.shape[1], "| plastics:", number_of_plastics)


# Step 2: Interpolate (remove readings, rebuild them, measure the error)
def remove_and_rebuild(keep_every_nth):
    """Keep every n-th reading (and always the last one), remove the rest,
    then guess everything back with a natural cubic spline.
    Returns the rebuilt spectra, the kept positions and the removed (hidden) positions."""
    kept = np.arange(0, len(wavenumbers), keep_every_nth)
    if kept[-1] != len(wavenumbers) - 1:
        kept = np.append(kept, len(wavenumbers) - 1)
    spline = CubicSpline(wavenumbers[kept], spectra[:, kept], axis=1, bc_type="natural")   # one spline per spectrum
    hidden = np.setdiff1d(np.arange(len(wavenumbers)), kept)
    return spline(wavenumbers), kept, hidden


def reconstruction_error(rebuilt, hidden):
    """Relative 2-norm error at the removed positions, averaged over all spectra:
    (length of the error vector) / (length of the true removed readings)."""
    error = np.linalg.norm(spectra[:, hidden] - rebuilt[:, hidden], axis=1)
    truth = np.linalg.norm(spectra[:, hidden], axis=1)
    return np.mean(error / truth)


rebuilt_spectra = {}          # the rebuilt spectra for each case
percent_kept = {}             # the real % of readings kept for each case
error_of_case = {}            # reconstruction error for each case
for n in KEEP_EVERY_NTH:
    if n == 1:                # nothing removed = baseline, error 0
        rebuilt_spectra[n], kept, error_of_case[n] = spectra, np.arange(len(wavenumbers)), 0.0
    else:
        rebuilt_spectra[n], kept, hidden = remove_and_rebuild(n)
        error_of_case[n] = reconstruction_error(rebuilt_spectra[n], hidden)
    percent_kept[n] = round(100 * len(kept) / len(wavenumbers), 2)


# Step 3: Cluster (slopes -> K-means -> purity)
def slopes_normalized(s):
    """Slope of every spectrum by central finite differences (np.gradient), then
    rescaled to average 0 and spread 1 so that only the SHAPE of the slope is compared."""
    slope = np.gradient(s, wavenumbers, axis=1)
    return (slope - slope.mean(axis=1, keepdims=True)) / slope.std(axis=1, keepdims=True)


def cluster_purity(groups):
    """In each group take the most common plastic, add up those counts, divide by 300.
    1.0 = every group contains only one plastic."""
    correct = 0
    for g in set(groups):
        correct += pd.Series(true_plastic[groups == g]).value_counts().iloc[0]
    return correct / len(groups)


group_of_spectrum = {}      # K-means group of every spectrum, for each case
purity_of_case = {}
for n in KEEP_EVERY_NTH:
    group_of_spectrum[n] = KMeans(n_clusters=number_of_plastics, n_init=10,
                                  random_state=RANDOM_SEED).fit_predict(slopes_normalized(rebuilt_spectra[n]))
    purity_of_case[n] = cluster_purity(group_of_spectrum[n])


# Step 4: Show results
results = pd.DataFrame({
    "percent_kept": [percent_kept[n] for n in KEEP_EVERY_NTH],
    "reconstruction_error": [error_of_case[n] for n in KEEP_EVERY_NTH],
    "purity": [purity_of_case[n] for n in KEEP_EVERY_NTH],
})
results.to_csv("results/final_results.csv", index=False)
print("\n", results.round(5).to_string(index=False))

# which plastics get mixed up: true plastic (rows) vs K-means group (columns), at every level
print("\nK-means groups (columns) vs true plastics (rows), at every level:")
with open("results/final_crosstabs.txt", "w") as f:
    for n in KEEP_EVERY_NTH:
        text = f"\n{percent_kept[n]}% of readings kept\n{pd.crosstab(true_plastic, group_of_spectrum[n]).to_string()}\n"
        print(text)
        f.write(text)

# the K-means output itself: which group every spectrum was put into, at every level
labels_table = pd.DataFrame({"spectrum": table["IDE"], "true_plastic": true_plastic})
for n in KEEP_EVERY_NTH:
    labels_table[f"group_{percent_kept[n]}%_kept"] = group_of_spectrum[n]
labels_table.to_csv("results/final_cluster_labels.csv", index=False)

def label_of(p):
    """Tick label for a real % kept, rounded like the results table (100, 50.0, 12.6, 6.3, 1.7, 0.86)."""
    return f"{p:.0f}" if p >= 100 else (f"{p:.1f}" if p >= 10 else f"{p:.2g}")

# Plot: error and purity against % of readings kept
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
left.plot(results.percent_kept[1:], results.reconstruction_error[1:], "o-")      # 100% has error 0
left.set_yscale("log")
left.set_ylabel("reconstruction error (relative 2-norm)")
right.plot(results.percent_kept, results.purity, "o-")
right.set_ylim(0, 1.05)
right.set_ylabel("K-means purity (1.0 = perfect)")
for axis in (left, right):
    axis.set_xscale("log", base=2)
    axis.invert_xaxis()                    # moving right = fewer readings kept
    axis.grid(alpha=.3)
    axis.set_xlabel("% of readings kept")
    axis.minorticks_off()
    first = 1 if axis is left else 0
    axis.set_xticks(results.percent_kept.values[first:])
    axis.set_xticklabels([label_of(p) for p in results.percent_kept.values[first:]])   # real % kept, same as the table
plt.tight_layout()
plt.savefig("results/final_results.png", dpi=110)

# Visual representation of clusters
# Each spectrum has 1869 numbers, so we squeeze them into 2 with PCA to get one dot per spectrum.
# The dots stay in the SAME place in every panel, and a colour means the same plastic in every panel.
# Top-left: the true plastics. Other panels: each K-means group gets the colour of the plastic that is
# most common inside it. A dot = spectrum placed in a group of its own plastic.
# A cross (x) = spectrum placed in a group of another plastic (a mistake); crosses = 300 x (1 - purity).
def plastic_of_group(groups):
    """Name every group after its most common plastic; return that name for every spectrum."""
    name = {g: pd.Series(true_plastic[groups == g]).value_counts().index[0] for g in set(groups)}
    return np.array([name[g] for g in groups])


dots = PCA(n_components=2).fit_transform((spectra - spectra.mean(axis=1, keepdims=True)) / spectra.std(axis=1, keepdims=True))
plastic_names = sorted(set(true_plastic))
colour_of = {name: plt.get_cmap("tab10")(i) for i, name in enumerate(plastic_names)}
fig, panels = plt.subplots(3, 3, figsize=(15, 13))
panels = panels.ravel()
for name in plastic_names:
    mask = true_plastic == name
    panels[0].scatter(dots[mask, 0], dots[mask, 1], s=14, color=colour_of[name], label=name)
panels[0].set_title("TRUE plastics"); panels[0].legend(fontsize=8)
for panel, n in zip(panels[1:], KEEP_EVERY_NTH):
    guessed = plastic_of_group(group_of_spectrum[n])          # plastic that the spectrum's group stands for
    correct = guessed == true_plastic
    for name in plastic_names:
        ok = correct & (guessed == name)
        bad = ~correct & (guessed == name)
        panel.scatter(dots[ok, 0], dots[ok, 1], s=14, color=colour_of[name])
        panel.scatter(dots[bad, 0], dots[bad, 1], s=40, marker="x", color=colour_of[name])
    panel.set_title(f"K-means, {percent_kept[n]}% kept, purity {purity_of_case[n]:.2f} ({(~correct).sum()} crosses)")
    panel.scatter([], [], s=14, color="gray", label="dot: right group")
    panel.scatter([], [], s=40, marker="x", color="gray", label="x: wrong group")
    panel.legend(fontsize=8)
for panel in panels:
    panel.set_xlabel("PCA direction 1"); panel.set_ylabel("PCA direction 2"); panel.grid(alpha=.3)
plt.tight_layout()
plt.savefig("results/final_cluster_picture.png", dpi=110)
print("\nsaved results/final_results.csv, final_cluster_labels.csv, final_crosstabs.txt, final_results.png, final_cluster_picture.png")

# Show the results as well (everything above is already saved to results/)
print("\nK-means group of every spectrum (first 10 rows; all rows are in results/final_cluster_labels.csv):")
print(labels_table.head(10).to_string(index=False))
if SHOW_PLOTS:
    plt.show()                             # opens both figures; the files were saved before this call

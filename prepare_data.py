#DO NOT RUN THIS FILE

# prepare_data.py -- builds data/ftir_c8_subset.csv (300 spectra) from the FULL FTIR-Plastics c8 file.
# Not needed to reproduce the results: the subset is already in data/. The full dataset
# (https://zenodo.org/records/10736650) is too large to include in the submission.
# Usage (from the project root):  python code/prepare_data.py <path to the full c8 csv>

"""
Step 1: load the FTIR-Plastics c8 file, run data-quality
checks, save a small reproducible subset, and draw an overview figure.
"""
import sys, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PER_CLASS = 50
SEED = 0

path = sys.argv[1]
os.makedirs("data", exist_ok=True)
os.makedirs("results", exist_ok=True)

df = pd.read_csv(path)
meta = df.iloc[:, :6]
vals = df.iloc[:, 6:].to_numpy(dtype=float)
if vals.shape[1] % 2:                       # drop a stray trailing column if any
    vals = vals[:, :-1]
X, Y = vals[:, 0::2], vals[:, 1::2]
poly = meta["Polymer"].to_numpy()

print("spectra:", X.shape[0], "| points per spectrum:", X.shape[1])
print("spectra per polymer:", pd.Series(poly).value_counts().to_dict())

# ---- data-quality checks
print("NaN in x:", int(np.isnan(X).sum()), "| NaN in y:", int(np.isnan(Y).sum()))
print("x identical in every spectrum? max |x - x_first| =", float(np.nanmax(np.abs(X - X[0]))))
step = np.diff(X[0])
print("x range: %.2f .. %.2f | step min/max: %.4f / %.4f" % (X[0].min(), X[0].max(), step.min(), step.max()))
print("y range: %.3f .. %.3f" % (np.nanmin(Y), np.nanmax(Y)))

d2 = np.abs(np.diff(Y, n=2, axis=1))
straight = float((d2 < 1e-9).mean())
print("share of points on perfectly straight segments: %.4f" % straight)
dup_mask = pd.DataFrame(Y).duplicated(keep="first").to_numpy()
print("exact duplicate spectra:", int(dup_mask.sum()))
print("duplicates per polymer:", pd.Series(poly[dup_mask]).value_counts().to_dict())
print("unique spectra per polymer:", pd.Series(poly[~dup_mask]).value_counts().to_dict())
# Same numbers filed under DIFFERENT polymers would be a labelling problem:
grp = pd.DataFrame({"h": pd.util.hash_pandas_object(pd.DataFrame(Y), index=False), "p": poly})
cross = int((grp.groupby("h")["p"].nunique() > 1).sum())
print("spectra values that appear under more than one polymer label:", cross)

# ---- reproducible subset
rng = np.random.default_rng(SEED)
idx = []
for p in sorted(set(poly)):
    ids = np.flatnonzero((poly == p) & ~dup_mask)      # unique spectra only
    idx += list(rng.choice(ids, size=min(PER_CLASS, len(ids)), replace=False))
idx = np.array(sorted(idx))
sub = pd.DataFrame(Y[idx], columns=[f"{v:.4f}" for v in X[0]])
sub.insert(0, "Polymer", poly[idx])
sub.insert(0, "IDE", meta["IDE"].to_numpy()[idx])
sub.to_csv("data/ftir_c8_subset.csv", index=False)
print("saved data/ftir_c8_subset.csv:", sub.shape, "| %.1f MB" % (os.path.getsize("data/ftir_c8_subset.csv") / 1e6))

# ---- overview figure
fig, ax = plt.subplots(2, 3, figsize=(13, 6), sharex=True)
for a, p in zip(ax.ravel(), sorted(set(poly))):
    rows = np.flatnonzero(poly == p)
    for r in rows[:3]:
        a.plot(X[0], Y[r], lw=.6, alpha=.7)
    a.plot(X[0], Y[rows].mean(axis=0), "k", lw=1.2, label="mean")
    a.set_title(p); a.legend()
fig.supxlabel("wavenumber (cm$^{-1}$)"); fig.supylabel("intensity")
plt.tight_layout(); plt.savefig("results/overview.png", dpi=110)
print("saved results/overview.png")
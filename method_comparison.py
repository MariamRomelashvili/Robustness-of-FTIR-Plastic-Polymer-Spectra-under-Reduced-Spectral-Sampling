# Method comparison (separate from the main pipeline).
# Question: which interpolation method rebuilds a spectrum best when readings are removed?
# Uses only 6 spectra (one per plastic). Nothing here is used by the main pipeline.
import os
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
import matplotlib
SHOW_PLOTS = True
if not SHOW_PLOTS:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("results", exist_ok=True)

#Load the subset and pick the first spectrum of each plastic.
sub = pd.read_csv("data/ftir_c8_subset.csv")
x = np.array([float(c) for c in sub.columns[2:]])
Y = sub.iloc[:, 2:].to_numpy(dtype=float)
polymer = sub["Polymer"].to_numpy()
pick = [np.flatnonzero(polymer == p)[0] for p in sorted(set(polymer))]
Y, polymer = Y[pick], polymer[pick]                 # now 6 spectra
print("spectra used:", list(polymer))

#Three interpolation methods: linear, cubic spline interpolation and lagrange interpolation
def linear(xk, yk, xq):
    return np.array([np.interp(xq, xk, row) for row in yk])

def spline(xk, yk, xq):
    return CubicSpline(xk, yk, axis=1, bc_type="natural")(xq)

# Calculate the Lagrange basis weights using the 4 nearest retained readings.
# Each weight determines how much its corresponding reading contributes to the estimated value at the missing position.
def local_lagrange(xk, yk, xq):
    # for each hidden position: cubic Lagrange polynomial through the 4 nearest kept readings
    j = np.clip(np.searchsorted(xk, xq) - 1, 0, len(xk) - 2)
    first = np.clip(j - 1, 0, len(xk) - 4)
    idx = first[:, None] + np.arange(4)
    xs = xk[idx]
    w = np.ones(idx.shape)
    for a in range(4):
        for b in range(4):
            if a != b:
                w[:, a] *= (xq - xs[:, b]) / (xs[:, a] - xs[:, b])
    return (yk[:, idx] * w).sum(axis=2)

methods = {"linear": linear, "cubic spline": spline, "local Lagrange": local_lagrange}

#Keep every k-th reading, rebuild the rest, measure the error on the hidden ones
rows = []
for k in [2, 4, 8, 16]:
    keep = np.arange(0, len(x), k)
    if keep[-1] != len(x) - 1:
        keep = np.append(keep, len(x) - 1)
    hidden = np.setdiff1d(np.arange(len(x)), keep)
    for name, f in methods.items():
        err = Y[:, hidden] - f(x[keep], Y[:, keep], x[hidden])          # error vectors
        # Calculate the relative 2-norm reconstruction error for each spectrum.
        # It compares the difference between the original and reconstructed
        # hidden readings relative to the magnitude of the original readings.
        rel = np.linalg.norm(err, axis=1) / np.linalg.norm(Y[:, hidden], axis=1)
        for p, r in zip(polymer, rel):
            rows.append((p, name, round(100 * len(keep) / len(x), 2), r))
res = pd.DataFrame(rows, columns=["polymer", "method", "kept_percent", "rel_error"])
res.to_csv("results/method_comparison.csv", index=False)

#plot and print results
print("\nmean relative error over the 6 spectra:")
print(res.groupby(["kept_percent", "method"])["rel_error"].mean().unstack().round(5).to_string())
print("\nrelative error per plastic at 12.5% kept:")
print(res[(res.kept_percent - 12.5).abs() < 0.5].pivot(index="polymer", columns="method",
      values="rel_error").round(5).to_string())

plt.figure(figsize=(6, 4))
for m in methods:
    s = res[res.method == m].groupby("kept_percent")["rel_error"].mean()
    plt.plot(s.index, s.values, "o-", label=m)
plt.xscale("log", base=2); plt.yscale("log"); plt.gca().invert_xaxis()
# show plain percentages (50, 25, 12.5, 6.25) instead of powers of 2
ticks = sorted(res.kept_percent.unique(), reverse=True)        # real positions of the points
plt.xticks(ticks, [f"{100 / k:g}" for k in [2, 4, 8, 16]])      # labels: 100/k = 50, 25, 12.5, 6.25
plt.minorticks_off()
plt.xlabel("% of readings kept"); plt.ylabel("relative 2-norm error")
plt.title("Method comparison (6 spectra)"); plt.grid(alpha=.3); plt.legend(); plt.tight_layout()
plt.savefig("results/method_comparison.png", dpi=110)
if SHOW_PLOTS:
    plt.show()

print("\nsaved results/method_comparison.csv and results/method_comparison.png")
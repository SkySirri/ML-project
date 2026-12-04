"""Fit a 4-component full-covariance GMM and plot it on the first two principal components.

Reuses the EM functions in gmm_em.py, which must be in the same folder.
"""
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse
from scipy.spatial.distance import cdist

import gmm_em as g

K = 4
MASS = 0.85           # probability mass inside each ellipse
MAX_POINTS = 8000     # training rows drawn (all rows are used for fitting)
SILHOUETTE_SAMPLE = 10000  # training rows used for the silhouette score
NAMES = ["gmm_train", "gmm_validate", "gmm_test"]
COLORS = ["#257de0", "#f2a600", "#008a17", "#ee7fac"]  # checked for color-blind separation
MARKERS = ["o", "s", "^", "D"]                         # so color is not the only cue
PLOT_FILE = "gmm_k4_pca.png"


def load_data():
    """Read and check the splits, then add noise to discrete columns."""
    frames = {name: pd.read_csv(f"{name}.csv") for name in NAMES}
    for name, df in frames.items():
        g.check_numeric(df.drop(columns=g.EXCLUDE), name)

    train = frames["gmm_train"]
    discrete = [c for c in train.columns.drop(g.EXCLUDE) if 2 <= train[c].nunique() <= 10]
    print(f"Adding noise to: {discrete}")
    steps = {c: np.diff(np.sort(train[c].unique())).min() for c in discrete}
    noise = np.random.default_rng(g.SEED)
    for name in NAMES:
        df = frames[name].copy()
        for c in discrete:
            df[c] = df[c].astype(float) + noise.uniform(-steps[c] / 2, steps[c] / 2, len(df))
        frames[name] = df
    return frames


def silhouette_values(X, labels, sample_size=SILHOUETTE_SAMPLE):
    """Silhouette value of each row in a random sample (Euclidean distance).

    Returns the values and the cluster label of each sampled row. Distances are
    computed within the sample only, because the cost grows with its size squared.
    """
    rng = np.random.default_rng(g.SEED)
    idx = rng.choice(len(X), size=min(sample_size, len(X)), replace=False)
    S, own = X[idx], labels[idx]
    present, own_col = np.unique(own, return_inverse=True)
    if len(present) < 2:
        raise ValueError("Silhouette score needs at least two non-empty clusters")
    onehot = np.eye(len(present))[own_col]
    counts = onehot.sum(axis=0)

    # sums[i, j] = total distance from sampled row i to all sampled rows in cluster j
    sums = np.vstack([cdist(S[start:start + 1000], S) @ onehot
                      for start in range(0, len(S), 1000)])
    rows = np.arange(len(S))
    own_count = counts[own_col]
    a = sums[rows, own_col] / np.maximum(own_count - 1, 1)  # mean distance within own cluster
    other = sums / counts
    other[rows, own_col] = np.inf
    b = other.min(axis=1)                                   # mean distance to nearest other cluster
    largest = np.maximum(a, b)
    s = np.divide(b - a, largest, out=np.zeros_like(a), where=largest > 0)
    s[own_count == 1] = 0                                   # convention for one-member clusters
    return s, own


def pca_2d(X):
    """Return the center, the (d, 2) projection matrix and the explained variance fractions."""
    center = X.mean(axis=0)
    values, vectors = np.linalg.eigh(np.cov(X, rowvar=False))
    order = np.argsort(values)[::-1][:2]
    W = vectors[:, order]
    W = W * np.sign(W[np.abs(W).argmax(axis=0), [0, 1]])  # fix the arbitrary sign
    return center, W, values[order] / values.sum()


def mass_ellipse(mean, cov, scale, **style):
    """Ellipse (x - mean)' cov^-1 (x - mean) = scale for a 2-D Gaussian."""
    values, vectors = np.linalg.eigh(cov)  # ascending order
    width, height = 2 * np.sqrt(scale * values[::-1])
    angle = np.degrees(np.arctan2(vectors[1, 1], vectors[0, 1]))
    return Ellipse(mean, width, height, angle=angle, fill=False, **style)


def plot(X, resp, params):
    center, W, explained = pca_2d(X)
    points = (X - center) @ W
    labels = resp.argmax(axis=1)
    # A linear projection of N(mu, S) is N(W'(mu - center), W' S W)
    means = (params["means"] - center) @ W
    covs = np.array([W.T @ S @ W for S in params["covs"]])
    scale = -2 * np.log(1 - MASS)  # chi-square quantile with 2 degrees of freedom

    print("\nCluster centers in the PCA plot:")
    for k in range(K):
        print(f"  cluster {k}: PC1={means[k, 0]:.3f}, PC2={means[k, 1]:.3f}")

    rng = np.random.default_rng(g.SEED)
    shown = rng.choice(len(X), size=min(MAX_POINTS, len(X)), replace=False)

    # constrained layout reserves room for the legend, both on screen and in the saved file
    fig, ax = plt.subplots(figsize=(12, 8), layout="constrained")
    handles = []
    print(f"\nComponent  weight  rows assigned  share of its mass inside its ellipse")
    for k in range(K):
        idx = shown[labels[shown] == k]
        ax.scatter(points[idx, 0], points[idx, 1], s=9, c=COLORS[k], marker=MARKERS[k],
                   alpha=0.35, linewidths=0)
        dark = tuple(0.6 * c for c in to_rgb(COLORS[k]))
        halo = [pe.withStroke(linewidth=5, foreground="white")]
        ax.add_patch(mass_ellipse(means[k], covs[k], scale, edgecolor=dark, linestyle=":",
                                  linewidth=2.5, path_effects=halo, zorder=3))
        ax.annotate(str(k), means[k], ha="center", va="center", fontsize=11, weight="bold",
                    zorder=4, bbox=dict(boxstyle="circle", fc="white", ec=dark, lw=2))
        handles.append(Line2D([], [], linestyle="", marker=MARKERS[k], color=COLORS[k],
                              markersize=8,
                              label=f"Cluster {k} (weight {params['weights'][k]:.2f})"))

        diff = points - means[k]
        distance = np.sum(diff * np.linalg.solve(covs[k], diff.T).T, axis=1)
        inside = resp[:, k] @ (distance <= scale) / resp[:, k].sum()
        print(f"{k:9d}  {params['weights'][k]:6.3f}  {np.sum(labels == k):13d}  {inside:.1%}")

    handles.append(Line2D([], [], linestyle=":", color="#666666", linewidth=2.5,
                          label=f"{MASS:.0%} mass of projected Gaussian"))
    ax.autoscale_view()
    ax.set_xlabel(f"PC1 ({explained[0]:.1%} of variance)")
    ax.set_ylabel(f"PC2 ({explained[1]:.1%} of variance)")
    ax.set_title(f"GMM with K={K}: training data on the first two principal components")
    ax.grid(color="#e7e7e7", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    fig.savefig(PLOT_FILE, dpi=150, bbox_inches="tight")
    print(f"\nSaved {PLOT_FILE} ({len(shown)} of {len(X)} training rows drawn)")
    plt.show()


def main():
    frames = load_data()
    prep = g.fit_preprocessor(frames["gmm_train"])
    data = {name: g.transform(df, prep) for name, df in frames.items()}
    X_train = data["gmm_train"]
    n, d = X_train.shape

    print(f"Training rows: {n}, features: {d}")
    run = g.fit(X_train, K)
    params = run["params"]
    print(f"Converged: {run['converged']} after {len(run['history'])} iterations")
    print(f"train_ll: {run['loglik']:.3f}")
    print(f"val_ll:   {g.e_step(data['gmm_validate'], params)[1].mean():.3f}")
    print(f"test_ll:  {g.e_step(data['gmm_test'], params)[1].mean():.3f}")
    print(f"BIC:      {g.bic(run['loglik'], K, n, d):.0f}")

    names = [f"cluster {k}" for k in range(K)]
    standardized = pd.DataFrame(params["means"], index=names, columns=prep["columns"])
    original = standardized * prep["std"] + prep["mean"]  # undo standardization
    print("\nCluster centers (units of the input CSV files):")
    print(original.T.to_string(float_format="{:.3f}".format))
    print("\nCluster centers (standardized: standard deviations from the training mean):")
    print(standardized.T.to_string(float_format="{:.3f}".format))

    for name, X in data.items():
        resp = g.e_step(X, params)[0]
        out = pd.DataFrame(resp, columns=[f"p_{k}" for k in range(K)])
        out.insert(0, "cluster", resp.argmax(axis=1))
        out.to_csv(f"{name}_k4_clusters.csv", index=False)

    np.savez("gmm_k4_params.npz", weights=params["weights"], means=params["means"],
             covariances=params["covs"], columns=np.array(prep["columns"], dtype=str),
             scale_mean=prep["mean"].to_numpy(), scale_std=prep["std"].to_numpy())

    resp_train = g.e_step(X_train, params)[0]
    s, sampled_labels = silhouette_values(X_train, resp_train.argmax(axis=1))
    print(f"\nSilhouette score ({len(s)} sampled training rows, {d} features): {s.mean():.3f}")
    for k in np.unique(sampled_labels):
        members = s[sampled_labels == k]
        print(f"  cluster {k}: mean {members.mean():.3f}, below zero {np.mean(members < 0):.1%}, "
              f"sampled rows {len(members)}")

    plot(X_train, resp_train, params)


if __name__ == "__main__":
    main()

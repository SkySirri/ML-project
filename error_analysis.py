"""Where does M1 succeed and fail? Uses saved test predictions; trains nothing."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "experiments"
MIN_GROUP = 100   # smallest feature subgroup that is reported
EDGES = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0]  # confidence bins


def load():
    """Join M1's test predictions with cluster labels and the unscaled features."""
    rows = pd.read_csv(OUT / "rows.csv")
    pred = pd.read_csv(OUT / "m1" / "test_predictions.csv")
    raw = pd.read_csv(ROOT / "complete_data.csv")
    chosen = rows.iloc[pred["row"].to_numpy()].reset_index(drop=True)
    original = raw.iloc[chosen["source_row"].to_numpy()].reset_index(drop=True)

    label = raw.columns[-1]
    pairs = pd.DataFrame({"y": pred["y"], "name": original[label]}).drop_duplicates()
    if len(pairs) != 2 or pairs["y"].nunique() != 2 or pairs["name"].nunique() != 2:
        raise ValueError("Labels do not line up; complete_data.csv may differ in row order")
    names = dict(zip(pairs["y"].astype(int), pairs["name"]))

    d = pd.DataFrame({"y": pred["y"].astype(int), "p": pred["p"], "cluster": chosen["cluster"]})
    d["wrong"] = (d["p"] >= 0.5).astype(int) != d["y"]
    d["confidence"] = np.maximum(d["p"], 1 - d["p"])
    features = original[raw.columns[1:-1]]  # without ID and label
    return d, features, names


def wilson(errors, n, z=1.96):
    """95% Wilson interval for an error rate."""
    rate = errors / n
    center = (rate + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(rate * (1 - rate) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return center - half, center + half


def by_confidence(d):
    bins = pd.cut(d["confidence"], EDGES, include_lowest=True, right=False)
    bins[d["confidence"] >= 1.0] = bins.cat.categories[-1]  # include exactly 1.0
    t = d.assign(bin=bins, expected=1 - d["confidence"]).groupby("bin", observed=False).agg(
        n=("wrong", "size"), errors=("wrong", "sum"),
        observed_error=("wrong", "mean"), expected_error=("expected", "mean"))
    t["share_of_test"] = t["n"] / len(d)
    t["share_of_errors"] = t["errors"] / max(d["wrong"].sum(), 1)
    t.index = [f"{lo:g}-{hi:g}" for lo, hi in zip(EDGES[:-1], EDGES[1:])]
    return t


def by_feature(d, features):
    """Error rate by feature value, or by quartile for features with many values."""
    records = []
    for column in features.columns:
        values = features[column]
        if values.nunique() > 10:
            values = pd.qcut(values, 4, duplicates="drop")
        for value, g in d.groupby(values, observed=True):
            if len(g) >= MIN_GROUP:
                low, high = wilson(g["wrong"].sum(), len(g))
                records.append({"feature": column, "value": str(value), "n": len(g),
                                "error_rate": g["wrong"].mean(), "ci_low": low, "ci_high": high,
                                "share_of_errors": g["wrong"].sum() / max(d["wrong"].sum(), 1)})
    return pd.DataFrame(records).sort_values("error_rate", ascending=False)


def plot(d, names, confidence):
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5), layout="constrained",
                                      gridspec_kw={"width_ratios": [1, 1.4]})
    rate = d.pivot_table(index="cluster", columns="y", values="wrong", aggfunc="mean")
    count = d.pivot_table(index="cluster", columns="y", values="wrong", aggfunc="size")
    cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#84b9f3", "#257de0", "#0e3d7e"])
    top = np.nanmax(rate.to_numpy()) or 1.0
    image = left.imshow(rate.to_numpy(dtype=float), cmap=cmap, vmin=0, vmax=top, aspect="auto")
    for i in range(rate.shape[0]):
        for j in range(rate.shape[1]):
            r, n = rate.iat[i, j], count.iat[i, j]
            if np.isfinite(r):
                left.text(j, i, f"{r:.1%}\nn={int(n):,}", ha="center", va="center",
                          color="white" if r > 0.5 * top else "#191919")
    left.set_xticks(range(rate.shape[1]), [names[c] for c in rate.columns])
    left.set_yticks(range(rate.shape[0]), [f"cluster {k}" for k in rate.index])
    left.set_xlabel("true class")
    left.set_title("Error rate by GMM cluster and true class")
    fig.colorbar(image, ax=left, label="error rate")

    x = np.arange(len(confidence))
    right.plot(x, confidence["observed_error"], color="#257de0", marker="o", lw=2,
               label="observed error rate")
    right.plot(x, confidence["expected_error"], color="#f47230", marker="s", lw=2, ls="--",
               label="error rate implied by predicted probabilities")
    right.set_xticks(x, [f"{b}\nn={n:,}" for b, n in zip(confidence.index, confidence["n"])],
                     fontsize=9)
    right.set_xlabel("confidence, max(p, 1 - p)")
    right.set_ylabel("error rate")
    right.set_ylim(bottom=0)
    right.set_title("Errors by model confidence")
    right.grid(color="#e7e7e7")
    right.legend(frameon=False)
    fig.savefig(OUT / "error_analysis.png", dpi=150)


def main():
    d, features, names = load()
    show = lambda t, **kw: print(t.to_string(float_format="{:.4f}".format, **kw))
    print(f"Test rows: {len(d)}, errors: {d['wrong'].sum()} ({d['wrong'].mean():.2%})")

    print("\nBy true class")
    classes = d.groupby("y")["wrong"].agg(n="size", errors="sum", error_rate="mean")
    show(classes.rename(index=names))

    print("\nBy confidence")
    confidence = by_confidence(d)
    show(confidence)

    print("\nBy cluster and true class")
    show(d.groupby(["cluster", "y"])["wrong"].agg(n="size", errors="sum", error_rate="mean")
         .rename(index=names, level="y"))

    groups = by_feature(d, features)
    groups.to_csv(OUT / "errors_by_subgroup.csv", index=False)
    print(f"\n10 feature subgroups with the highest error rates (n >= {MIN_GROUP})")
    show(groups.head(10), index=False)

    mistakes = pd.concat([d, features], axis=1)[d["wrong"]]
    mistakes = mistakes.sort_values("confidence", ascending=False)
    mistakes.to_csv(OUT / "misclassified.csv", index=False)
    print(f"\nErrors made with confidence of at least 0.99: "
          f"{(mistakes['confidence'] >= 0.99).sum()}")

    plot(d, names, confidence)
    print(f"Saved error_analysis.png, errors_by_subgroup.csv and misclassified.csv in {OUT}")


if __name__ == "__main__":
    main()

"""Build the input files for experiments M1, V1 and V2. Trains nothing."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "gmm"))
import gmm_em as g  # noqa: E402

DATA = ROOT / "complete_data_normalized.csv"
PARAMS = ROOT / "gmm" / "gmm_k4_params.npz"
GMM_TRAIN = ROOT / "gmm" / "gmm_train.csv"
OUT = ROOT / "experiments"
NOISE_DRAWS = 20  # memberships are averaged over this many noise draws


def load_clean():
    """Drop the ID column and any incomplete rows, so all experiments use identical rows."""
    raw = pd.read_csv(DATA)
    if raw.shape[1] != 24:
        raise ValueError(f"Expected 24 columns (ID, 22 features, label), found {raw.shape[1]}")
    print(f"Dropping ID column: {raw.columns[0]!r}")
    data = raw.iloc[:, 1:].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    keep = data.notna().all(axis=1)
    print(f"Dropping {(~keep).sum()} of {len(data)} rows with missing or non-numeric values")
    if keep.mean() < 0.95:
        raise ValueError("More than 5% of rows would be dropped; check for a text column")
    data = data[keep]
    label = data.columns[-1]
    if set(data[label].unique()) != {0, 1}:
        raise ValueError(f"Label column {label!r} must contain both 0 and 1 and nothing else")
    print(f"Label column: {label!r}")
    return data.drop(columns=label), data[label].astype(int)


def memberships(features):
    """K=4 posterior probabilities for every row, with the GMM's preprocessing."""
    saved = np.load(PARAMS)
    columns = saved["columns"].tolist()
    unknown = [c for c in columns if c not in features.columns]
    if unknown:
        raise ValueError(f"GMM columns that are not network features (label or ID?): {unknown}")
    print(f"GMM uses {len(columns)} features; not used: "
          f"{[c for c in features.columns if c not in columns]}")
    params = {"weights": saved["weights"], "means": saved["means"],
              "chols": np.linalg.cholesky(saved["covariances"])}

    train = pd.read_csv(GMM_TRAIN)
    steps = {j: np.diff(np.sort(train[c].unique())).min()
             for j, c in enumerate(columns) if 2 <= train[c].nunique() <= 10}
    x = features[columns].to_numpy(dtype=float)
    rng = np.random.default_rng(g.SEED)
    total, loglik = 0.0, 0.0
    for _ in range(NOISE_DRAWS):
        noisy = x.copy()
        for j, step in steps.items():
            noisy[:, j] += rng.uniform(-step / 2, step / 2, len(x))
        resp, log_px = g.e_step((noisy - saved["scale_mean"]) / saved["scale_std"], params)
        total = total + resp
        loglik += log_px.mean() / NOISE_DRAWS
    print(f"Mean GMM log-likelihood: {loglik:.3f} (should be near the K=4 train_ll)")
    return total / NOISE_DRAWS


def main():
    features, y = load_clean()
    resp = memberships(features)
    probs = pd.DataFrame(resp, columns=[f"p_{k}" for k in range(resp.shape[1])],
                         index=features.index)
    OUT.mkdir(exist_ok=True)
    inputs = {"m1": features, "v1": probs, "v2": pd.concat([features, probs], axis=1)}
    for name, x in inputs.items():
        pd.concat([x, y], axis=1).to_csv(OUT / f"{name}.csv", index=False)  # label last
        print(f"experiments/{name}.csv: {len(x)} rows, {x.shape[1]} features")
    pd.DataFrame({"source_row": features.index, "cluster": resp.argmax(axis=1), # points are attributed to the cluster w largest probability
                  "label": y.to_numpy()}).to_csv(OUT / "rows.csv", index=False)


if __name__ == "__main__":
    main()

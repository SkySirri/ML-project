"""Compare the majority baseline, M1, V1 and V2, then break M1 down by cluster (A1)."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

OUT = Path(__file__).resolve().parent / "experiments"


def load_predictions(rows):
    """Read each run's test predictions and confirm that all runs share one test set."""
    runs = {}
    for name in ["m1", "v1", "v2"]:
        df = pd.read_csv(OUT / name / "test_predictions.csv").sort_values("row")
        df = df.reset_index(drop=True)
        if df["row"].duplicated().any() or not df["row"].between(0, len(rows) - 1).all():
            raise ValueError(f"{name}: invalid row indices")
        if not np.array_equal(df["y"], rows["label"].to_numpy()[df["row"]]):
            raise ValueError(f"{name}: labels do not match rows.csv; check the saved indices")
        if runs and not np.array_equal(df["row"], runs["m1"]["row"]):
            raise ValueError(f"{name}: test rows differ from M1")
        runs[name] = df
    return runs


def metrics(y, p, predicted):
    n1 = y.sum()
    n0 = len(y) - n1
    auc = (rankdata(p)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    q = np.clip(p, 1e-12, 1 - 1e-12)
    log_loss = -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))
    return {"accuracy": np.mean(predicted == y), "auc": auc, "log_loss": log_loss}


def main():
    rows = pd.read_csv(OUT / "rows.csv")
    runs = load_predictions(rows)
    test = runs["m1"]["row"].to_numpy()
    y = runs["m1"]["y"].to_numpy()
    others = rows.drop(index=test)  # training and validation rows

    rate = others["label"].mean()
    constant = np.full(len(y), rate)
    table = {"majority": metrics(y, constant, np.full(len(y), int(rate > 0.5)))}
    for name, df in runs.items():
        p = df["p"].to_numpy()
        table[name] = metrics(y, p, (p >= 0.5).astype(int))
    overall = pd.DataFrame(table).T
    print(f"Test rows: {len(y)}\n")
    print(overall.to_string(float_format="{:.4f}".format))
    overall.to_csv(OUT / "results_overall.csv", index_label="model")

    cluster = rows["cluster"].to_numpy()[test]
    correct = (runs["m1"]["p"].to_numpy() >= 0.5).astype(int) == y
    records = []
    for k in sorted(rows["cluster"].unique()):
        mine = cluster == k
        reference = others.loc[others["cluster"] == k, "label"]
        if not mine.any() or reference.empty:
            print(f"Cluster {k}: skipped (no test or no non-test rows)")
            continue
        majority = int(reference.mean() > 0.5)
        records.append({"cluster": k, "test_rows": int(mine.sum()),
                        "label1_rate": y[mine].mean(),
                        "m1_accuracy": correct[mine].mean(),
                        "cluster_majority_accuracy": np.mean(y[mine] == majority)})
    by_cluster = pd.DataFrame(records)
    by_cluster["m1_gain"] = by_cluster["m1_accuracy"] - by_cluster["cluster_majority_accuracy"]
    print("\nA1: M1 by GMM cluster")
    print(by_cluster.to_string(index=False, float_format="{:.4f}".format))
    by_cluster.to_csv(OUT / "results_by_cluster.csv", index=False)


if __name__ == "__main__":
    main()

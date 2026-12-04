"""
Train the one-hidden-layer network (22 -> 32 ReLU -> 1 sigmoid) with mini-batch SGD.
Everything numerical is plain NumPy; matplotlib is used only to draw the plots.

Usage:   python3 train.py --csv airline.csv
The CSV must be numeric, with a header row, 22 feature columns, and the 0/1
satisfaction label in the LAST column. Rows containing missing values are dropped.

Writes test_predictions.csv (columns row, y, p) to the current directory. "row" is the
zero-based data-row position in the input CSV, not counting the header.
"""
import argparse
import os
import warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from forward_pass import init_params, sigmoid, standardize
from backprop import backward as backward_single, forward as forward_single


# ------------------------------------------------------------------- data
def load_csv(path, return_rows=False):
    """Load and validate the dataset. Raises ValueError with a helpful message on bad input.
    With return_rows=True, also return each kept example's data-row position in the file."""
    if not os.path.isfile(path):
        raise ValueError("file not found: %r. Check the path (it should point to a .csv file)." % path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        data = np.genfromtxt(path, delimiter=",", skip_header=1, ndmin=2)
    if data.size == 0:
        raise ValueError("%r has no data rows. Expected a header row followed by numeric rows." % path)
    n_cols = data.shape[1]
    if n_cols < 2:
        raise ValueError("found only %d column. Expected 22 feature columns followed by the 0/1 label "
                         "column, comma-separated." % n_cols)

    finite = np.isfinite(data).all(axis=1)
    if not finite.any():
        text_cols = np.where(~np.isfinite(data).any(axis=0))[0].tolist()
        raise ValueError("no usable rows: every row has a missing or non-numeric value. Columns with no "
                         "numeric values (0-based): %s. All columns must be numeric, so encode categories "
                         "first (e.g. Male=0, Female=1)." % text_cols)
    if not finite.all():
        print("note: dropped %d of %d rows with missing or non-numeric values."
              % ((~finite).sum(), len(finite)))
    data = data[finite]

    labels = data[:, -1]
    if not np.isin(labels, (0.0, 1.0)).all():
        raise ValueError("the last column must be the satisfaction label coded 0/1, but it contains values "
                         "such as %s. Put the label in the last column and encode it as 0/1."
                         % np.unique(labels)[:5].tolist())
    n_pos = int(labels.sum()); n_neg = len(labels) - n_pos
    if len(labels) < 100 or min(n_pos, n_neg) < 20:
        raise ValueError("not enough data to split into train/validation/test: %d rows (%d label 1, %d "
                         "label 0). Need at least 100 rows and 20 of each class." % (len(labels), n_pos, n_neg))
    if n_cols - 1 != 22:
        print("note: expected 22 feature columns, found %d; the input layer will be sized to %d."
              % (n_cols - 1, n_cols - 1))
    if return_rows:
        return data[:, :-1], labels, np.flatnonzero(finite)
    return data[:, :-1], labels


def stratified_split(y, fracs, rng):
    """Split indices into train/val/test keeping the class ratio in each part."""
    parts = [[], [], []]
    for label in (0.0, 1.0):
        idx = rng.permutation(np.where(y == label)[0])
        a = int(fracs[0] * len(idx)); b = a + int(fracs[1] * len(idx))
        parts[0].append(idx[:a]); parts[1].append(idx[a:b]); parts[2].append(idx[b:])
    return [rng.permutation(np.concatenate(p)) for p in parts]


# ------------------------------------------- batched forward / backward / loss
def forward_batch(X, params):
    Z1 = X @ params["W1"] + params["b1"]            # (B, 32)
    A1 = np.maximum(0.0, Z1)                        # (B, 32)
    Z2 = A1 @ params["W2"] + params["b2"]           # (B, 1)
    return sigmoid(Z2), Z2, (X, Z1, A1)

def bce_logits(Z2, y):
    """Mean binary cross-entropy from logits (stable form); y has shape (B,1)."""
    return np.mean(np.maximum(Z2, 0.0) - Z2 * y + np.log1p(np.exp(-np.abs(Z2))))

def backward_batch(cache, P, y, params):
    """Gradients of the MEAN loss over the batch (same equations as the single-example case)."""
    X, Z1, A1 = cache
    B = X.shape[0]
    d2 = (P - y) / B                                 # (B, 1)   dL/dZ2
    d1 = (d2 @ params["W2"].T) * (Z1 > 0)            # (B, 32)  dL/dZ1
    return {"W2": A1.T @ d2, "b2": d2.sum(axis=0),
            "W1": X.T @ d1,  "b1": d1.sum(axis=0)}

def evaluate(X, y, params):
    P, Z2, _ = forward_batch(X, params)
    y2 = y.reshape(-1, 1)
    return bce_logits(Z2, y2), np.mean((P >= 0.5) == (y2 == 1))

def auc(scores, y):
    """Area under the ROC curve via the rank-sum (Mann-Whitney) formula."""
    ranks = np.empty(len(scores))
    ranks[np.argsort(scores)] = np.arange(1, len(scores) + 1)
    n_pos = y.sum(); n_neg = len(y) - n_pos
    return (ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


# --------------------------------------------------------------------- training
def train(params, Xtr, ytr, Xva, yva, lr, batch_size, max_epochs, patience,
          lr_patience, lr_factor, min_delta, rng, verbose=False):
    """
    Mini-batch SGD with
      - reduce-on-plateau: lr *= lr_factor after `lr_patience` epochs without a
        validation-loss improvement of at least min_delta;
      - early stopping: stop after `patience` such epochs, restoring the best weights.
    """
    hist = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "lr": []}
    best = {"val": np.inf, "epoch": 0, "params": {k: v.copy() for k, v in params.items()}}
    since_best = 0
    n = len(Xtr)
    for epoch in range(1, max_epochs + 1):
        order = rng.permutation(n)                          # reshuffle every epoch
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            P, _, cache = forward_batch(Xtr[idx], params)
            g = backward_batch(cache, P, ytr[idx].reshape(-1, 1), params)
            for k in params:
                params[k] -= lr * g[k]                       # gradient-descent update

        tl, ta = evaluate(Xtr, ytr, params)
        vl, va = evaluate(Xva, yva, params)
        for k, v in zip(hist, (tl, vl, ta, va, lr)):
            hist[k].append(v)
        if verbose and (epoch % 5 == 0 or epoch == 1):
            print("epoch %3d  lr %.4f  train %.4f / %.4f  val %.4f / %.4f"
                  % (epoch, lr, tl, ta, vl, va))

        if vl < best["val"] - min_delta:
            best = {"val": vl, "epoch": epoch, "params": {k: v.copy() for k, v in params.items()}}
            since_best = 0
        else:
            since_best += 1
            if since_best % lr_patience == 0:
                lr *= lr_factor
            if since_best >= patience:
                if verbose:
                    print("early stop at epoch %d (best epoch %d)" % (epoch, best["epoch"]))
                break
    return hist, best


# --------------------------------------------------------------------------- main
if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Train a one-hidden-layer neural network (from scratch, NumPy) to predict "
                    "airline customer satisfaction.",
        epilog="CSV format: a header row, then numeric rows with 22 feature columns followed by the "
               "0/1 satisfaction label as the LAST column. Rows with missing values are dropped.",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True, metavar="FILE", help="path to the dataset CSV")
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    try:
        X, y, rows = load_csv(args.csv, return_rows=True)
    except ValueError as e:
        ap.error(str(e))
    print("loaded", X.shape, " fraction satisfied = %.3f" % y.mean())

    itr, iva, ite = stratified_split(y, (0.70, 0.15, 0.15), rng)
    mu, sd = X[itr].mean(axis=0), X[itr].std(axis=0)         # training statistics only
    Xtr, Xva, Xte = [standardize(X[i], mu, sd) for i in (itr, iva, ite)]
    ytr, yva, yte = y[itr], y[iva], y[ite]
    print("split sizes train/val/test:", len(ytr), len(yva), len(yte),
          " positive rate: %.3f / %.3f / %.3f" % (ytr.mean(), yva.mean(), yte.mean()))
    D = Xtr.shape[1]
    H, BATCH = 32, 256

    # ---- sanity: batched gradients == average of the single-example gradients ----
    p0 = init_params(D, H, seed=0)
    P, _, cache = forward_batch(Xtr[:8], p0)
    gb = backward_batch(cache, P, ytr[:8].reshape(-1, 1), p0)
    gs = {k: np.zeros_like(v) for k, v in p0.items()}
    for i in range(8):
        pi, _, ci = forward_single(Xtr[i], p0)
        gi = backward_single(ci, pi, ytr[i], p0)
        for k in gs:
            gs[k] += gi[k] / 8
    print("batched vs single-example gradients, max abs diff: %.2e"
          % max(np.max(np.abs(gb[k] - gs[k])) for k in gb))
    print("initial loss %.4f (ln 2 = %.4f)\n" % (evaluate(Xtr, ytr, p0)[0], np.log(2)))

    # ---- learning-rate sweep: 15 epochs each, constant lr, same init and batch order ----
    lrs = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
    sweep = {}
    for lr in lrs:
        h, _ = train(init_params(D, H, seed=0), Xtr, ytr, Xva, yva, lr=lr, batch_size=BATCH,
                     max_epochs=15, patience=10**9, lr_patience=10**9, lr_factor=1.0,
                     min_delta=0.0, rng=np.random.default_rng(1))
        sweep[lr] = h["val_loss"]
        print("lr %-6g  val loss after 1 / 5 / 15 epochs: %.4f / %.4f / %.4f"
              % (lr, h["val_loss"][0], h["val_loss"][4], h["val_loss"][-1]))

    fig, ax = plt.subplots(figsize=(6, 4))
    for lr in lrs:
        ax.plot(range(1, 16), sweep[lr], marker="o", ms=3, label="lr = %g" % lr)
    ax.set_xlabel("epoch"); ax.set_ylabel("validation loss (BCE)")
    ax.set_title("Learning-rate sweep (batch size %d, constant lr)" % BATCH)
    ax.legend(); ax.grid(alpha=0.3); fig.tight_layout()
    fig.savefig("lr_sweep.png", dpi=150); plt.close(fig)

    stable = [l for l in lrs if np.all(np.isfinite(sweep[l]))]   # drop diverged runs
    print("diverged (NaN) learning rates:", [l for l in lrs if l not in stable])
    best_lr = min(stable, key=lambda l: sweep[l][-1])           # best val loss at epoch 15
    print("\nchosen initial learning rate:", best_lr, "\n")

    # ---- final training run ----
    params = init_params(D, H, seed=0)
    hist, best = train(params, Xtr, ytr, Xva, yva, lr=best_lr, batch_size=BATCH,
                       max_epochs=150, patience=12, lr_patience=4, lr_factor=0.5,
                       min_delta=1e-4, rng=np.random.default_rng(2), verbose=True)

    params = best["params"]                                   # restore best weights
    tl, ta = evaluate(Xtr, ytr, params)
    vl, va = evaluate(Xva, yva, params)
    el, ea = evaluate(Xte, yte, params)                       # test set used exactly once
    Pte = forward_batch(Xte, params)[0].ravel()
    np.savetxt("test_predictions.csv", np.column_stack([rows[ite], yte, Pte]), delimiter=",",
               header="row,y,p", comments="", fmt=["%d", "%d", "%.17g"])
    print("\nbest epoch %d" % best["epoch"])
    print("train: loss %.4f acc %.4f" % (tl, ta))
    print("val:   loss %.4f acc %.4f" % (vl, va))
    print("test:  loss %.4f acc %.4f  AUC %.4f" % (el, ea, auc(Pte, yte)))
    maj = max(yte.mean(), 1 - yte.mean())
    print("majority-class baseline accuracy on test: %.4f" % maj)

    # ---- training-behaviour plots ----
    ep = np.arange(1, len(hist["val_loss"]) + 1)
    fig, axs = plt.subplots(3, 1, figsize=(7, 11))
    axs[0].plot(ep, hist["train_loss"], label="train"); axs[0].plot(ep, hist["val_loss"], label="validation")
    axs[0].axvline(best["epoch"], color="gray", ls="--", lw=1, label="best epoch (restored)")
    axs[0].set_title("Loss (binary cross-entropy)"); axs[0].set_xlabel("epoch")
    axs[0].set_ylabel("binary cross-entropy loss"); axs[0].legend()
    axs[1].plot(ep, hist["train_acc"], label="train"); axs[1].plot(ep, hist["val_acc"], label="validation")
    axs[1].axvline(best["epoch"], color="gray", ls="--", lw=1)
    axs[1].set_title("Accuracy"); axs[1].set_xlabel("epoch")
    axs[1].set_ylabel("accuracy (fraction correct)"); axs[1].legend()
    axs[2].plot(ep, hist["lr"]); axs[2].set_yscale("log")
    axs[2].set_title("Learning rate (halved on plateau)"); axs[2].set_xlabel("epoch")
    axs[2].set_ylabel("learning rate (log scale)")
    for a in axs:
        a.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig("training_curves.png", dpi=150); plt.close(fig)
    print("saved test_predictions.csv, lr_sweep.png and training_curves.png")

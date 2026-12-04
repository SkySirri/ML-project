"""Gaussian mixture model (full covariance) fitted with EM."""
import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular  # linear algebra only

SEED = 6969
K_VALUES = range(1, 20)   # numbers of components to try
N_INIT = 3               # random restarts per K
MAX_ITER = 200           # iteration limit
TOL = 1e-4               # threshold on change in mean log-likelihood per row
REG_COVAR = 1e-6         # added to covariance diagonals (features are standardized)
EXCLUDE = []             # column names to leave out of the model, e.g. a label column


# ---------------------------------------------------------------- preprocessing
def check_numeric(df, name):
    """Raise ValueError at the first value that is not a finite integer or real number."""
    if df.empty:
        raise ValueError(f"{name}.csv has no data")
    for column in df.columns:
        values = df[column]
        if pd.api.types.is_bool_dtype(values):  # True/False are not accepted
            bad = np.ones(len(values), dtype=bool)
        else:
            numbers = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
            bad = ~np.isfinite(numbers)
        if bad.any():
            row = int(np.argmax(bad))
            raise ValueError(f"{name}.csv, column '{column}', data row {row + 1}: "
                             f"non-numeric, missing or infinite value '{values.iloc[row]}'")


def fit_preprocessor(df):
    """Learn column selection and scaling from the training data only."""
    numeric = df.drop(columns=EXCLUDE).astype(float)
    mean, std = numeric.mean(), numeric.std(ddof=0)

    keep = std[std > 1e-12].index.tolist()
    dropped = [c for c in numeric.columns if c not in keep]
    if dropped:
        print(f"Dropping constant columns: {dropped}")
    if not keep:
        raise ValueError("No non-constant columns")
    return {"columns": keep, "mean": mean[keep], "std": std[keep]}


def transform(df, prep):
    x = df[prep["columns"]].astype(float)
    return ((x - prep["mean"]) / prep["std"]).to_numpy()


# ------------------------------------------------------------------- EM pieces
def safe_cholesky(cov):
    """Cholesky factorization, adding increasing diagonal jitter if it fails."""
    identity = np.eye(len(cov))
    jitter = 0.0
    for _ in range(10):
        try:
            adjusted = cov + jitter * identity
            return adjusted, np.linalg.cholesky(adjusted)
        except np.linalg.LinAlgError:
            jitter = max(jitter * 10, REG_COVAR)
    raise np.linalg.LinAlgError("Covariance is not positive definite; increase REG_COVAR")


def e_step(X, params):
    """Return responsibilities (N, K) and log p(x) for each row (N,)."""
    n, d = X.shape
    k_total = len(params["weights"])
    log_joint = np.empty((n, k_total))
    for k in range(k_total):
        L = params["chols"][k]
        z = solve_triangular(L, (X - params["means"][k]).T, lower=True)
        mahalanobis = np.sum(z ** 2, axis=0)
        log_det = 2 * np.sum(np.log(np.diag(L)))
        log_joint[:, k] = np.log(params["weights"][k]) - 0.5 * (
            d * np.log(2 * np.pi) + log_det + mahalanobis)

    # log-sum-exp avoids underflow of very small densities
    largest = log_joint.max(axis=1, keepdims=True)
    log_px = largest[:, 0] + np.log(np.exp(log_joint - largest).sum(axis=1))
    resp = np.exp(log_joint - log_px[:, None])
    return resp, log_px


def m_step(X, resp, global_cov, rng):
    """Update weights, means and covariances. Re-seed components that have collapsed."""
    n, d = X.shape
    k_total = resp.shape[1]
    counts = resp.sum(axis=0)
    weights = counts / n
    means = np.empty((k_total, d))
    covs = np.empty((k_total, d, d))
    chols = np.empty((k_total, d, d))
    reseeded = False

    for k in range(k_total):
        if k_total > 1 and counts[k] < d + 1:  # too few points for a full covariance
            means[k] = X[rng.integers(n)]
            cov = global_cov.copy()
            weights[k] = 1 / k_total
            reseeded = True
        else:
            means[k] = resp[:, k] @ X / counts[k]
            diff = X - means[k]
            cov = (resp[:, k][:, None] * diff).T @ diff / counts[k]
        cov = (cov + cov.T) / 2 + REG_COVAR * np.eye(d)
        covs[k], chols[k] = safe_cholesky(cov)

    weights = np.maximum(weights, 1e-12)
    weights /= weights.sum()
    return {"weights": weights, "means": means, "covs": covs, "chols": chols}, reseeded


# -------------------------------------------------------------- initialization
def kmeans_labels(X, k_total, rng, n_iter=10):
    """k-means++ seeding followed by a few Lloyd iterations."""
    n = len(X)
    centers = [X[rng.integers(n)]]
    dist2 = np.sum((X - centers[0]) ** 2, axis=1)
    for _ in range(1, k_total):
        total = dist2.sum()
        p = dist2 / total if total > 0 else None
        centers.append(X[rng.choice(n, p=p)])
        dist2 = np.minimum(dist2, np.sum((X - centers[-1]) ** 2, axis=1))
    centers = np.array(centers)

    def assign():
        d2 = np.stack([np.sum((X - c) ** 2, axis=1) for c in centers], axis=1)
        return d2.argmin(axis=1)

    for _ in range(n_iter):
        labels = assign()
        for k in range(k_total):
            if np.any(labels == k):
                centers[k] = X[labels == k].mean(axis=0)
    return assign()


def fit_once(X, k_total, rng):
    d = X.shape[1]
    global_cov = np.atleast_2d(np.cov(X, rowvar=False, ddof=0))
    resp = np.eye(k_total)[kmeans_labels(X, k_total, rng)]
    params, _ = m_step(X, resp, global_cov + REG_COVAR * np.eye(d), rng)

    history, previous, converged = [], -np.inf, False
    for _ in range(MAX_ITER):
        resp, log_px = e_step(X, params)
        current = log_px.mean()
        history.append(current)
        if abs(current - previous) < TOL:
            converged = True
            break
        params, reseeded = m_step(X, resp, global_cov, rng)
        previous = -np.inf if reseeded else current

    final = e_step(X, params)[1].mean()
    return {"params": params, "loglik": final, "history": history, "converged": converged}


def fit(X, k_total):
    """Best of N_INIT restarts, judged by training log-likelihood."""
    if len(X) < k_total * (X.shape[1] + 1):
        raise ValueError(f"Too few rows ({len(X)}) for K={k_total} with full covariance")
    rng = np.random.default_rng([SEED, k_total])
    return max((fit_once(X, k_total, rng) for _ in range(N_INIT)),
               key=lambda run: run["loglik"])


# The Bayesian Information Criterion, only printed as a diagnostic
def bic(loglik, k_total, n, d):
    n_params = (k_total - 1) + k_total * d + k_total * d * (d + 1) // 2
    return -2 * n * loglik + n_params * np.log(n)


# ------------------------------------------------------------------------ main
def main():
    names = ["gmm_train", "gmm_validate", "gmm_test"]
    frames = {name: pd.read_csv(f"{name}.csv") for name in names}
    for name, df in frames.items():  # validate every file before any fitting
        check_numeric(df.drop(columns=EXCLUDE), name)

    # ADDING NOISE, NOT SURE IF GOOD IDEA
    train = frames["gmm_train"]
    discrete = [c for c in train.columns if 2 <= train[c].nunique() <= 10]
    print(f"Adding noise to: {discrete}")
    noise = np.random.default_rng(SEED)
    for name, df in frames.items():
        df = df.astype(float)
        for c in discrete:
            step = np.diff(np.sort(train[c].unique())).min()
            df[c] += noise.uniform(-step / 2, step / 2, len(df))
        frames[name] = df
    # -----------------------------

    prep = fit_preprocessor(frames["gmm_train"])
    data = {name: transform(df, prep) for name, df in frames.items()}
    X_train, X_val, X_test = (data[name] for name in names)

    n, d = X_train.shape
    print(f"Training rows: {n}, features: {d}: {prep['columns']}\n")
    print(" K  train_ll    val_ll           BIC  iters  converged")

    results = {}
    for k in K_VALUES:
        if n < k * (d + 1):
            print(f"{k:2d}  skipped: too few rows")
            continue
        run = fit(X_train, k)
        run["val"] = e_step(X_val, run["params"])[1].mean()
        results[k] = run
        print(f"{k:2d}  {run['loglik']:8.3f}  {run['val']:8.3f}  "
              f"{bic(run['loglik'], k, n, d):12.0f}  {len(run['history']):5d}  {run['converged']}")

    best_k = max(results, key=lambda k: results[k]["val"])
    best = results[best_k]
    params = best["params"]
    print(f"\nSelected K={best_k} (highest validation log-likelihood)")
    if best_k == max(results):
        print("Warning: selected K is the largest tried. Check the caveats or widen K_VALUES.")
    print(f"Test mean log-likelihood: {e_step(X_test, params)[1].mean():.3f}")
    print(f"Mixture weights: {np.round(params['weights'], 3)}")

    for name, X in data.items():
        resp = e_step(X, params)[0]
        out = pd.DataFrame(resp, columns=[f"p_{k}" for k in range(best_k)])
        out.insert(0, "cluster", resp.argmax(axis=1))
        out.to_csv(f"{name}_clusters.csv", index=False)

    np.savez("gmm_params.npz", weights=params["weights"], means=params["means"],
             covariances=params["covs"], columns=np.array(prep["columns"], dtype=str),
             scale_mean=prep["mean"].to_numpy(),
             scale_std=prep["std"].to_numpy())


if __name__ == "__main__":
    main()

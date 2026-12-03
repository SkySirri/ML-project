"""
One-hidden-layer neural network, forward pass only, using NumPy arrays and
basic operations (matrix multiply, exp, log, max). No ML library code.

Architecture:  x (22) -> Linear -> ReLU (H hidden units) -> Linear -> Sigmoid -> p(satisfied)
Loss:          binary cross-entropy
"""
import numpy as np

# ---------------------------------------------------------------- dimensions
D = 22   # input features (8 passenger/flight features + 14 service ratings)
H = 32   # hidden units (a free hyperparameter)
# N = number of examples in a batch (rows of X); not fixed by the architecture.

# --------------------------------------------------------------- parameters
def init_params(D, H, seed=0):
    rng = np.random.default_rng(seed)
    return {
        # W1: (D, H)  - column j holds the weights of hidden unit j
        # He initialization (std = sqrt(2/fan_in)) is matched to ReLU.
        "W1": rng.normal(0.0, np.sqrt(2.0 / D), size=(D, H)),
        "b1": np.zeros(H),                      # (H,)
        # W2: (H, 1)  - combines the H hidden activations into one score
        # Xavier-style scale (std = sqrt(1/fan_in)) since the output is a sigmoid.
        "W2": rng.normal(0.0, np.sqrt(1.0 / H), size=(H, 1)),
        "b2": np.zeros(1),                      # (1,)
    }

# --------------------------------------------------------------- activations
def relu(z):
    """Elementwise max(0, z). Gives the network its nonlinearity."""
    return np.maximum(0.0, z)

def sigmoid(z):
    """Elementwise 1 / (1 + e^-z), computed so exp() never overflows."""
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    e = np.exp(z[~pos])                         # z < 0, so e is in (0, 1)
    out[~pos] = e / (1.0 + e)
    return out

# ------------------------------------------------------------------ forward
def forward(X, params):
    """
    X: (N, D) standardized features.
    Returns p: (N, 1) predicted probabilities, z2: (N, 1) logits, and a cache
    of intermediates (needed later if you implement backpropagation).
    """
    W1, b1, W2, b2 = params["W1"], params["b1"], params["W2"], params["b2"]

    z1 = X @ W1 + b1        # (N, D) @ (D, H) + (H,)  -> (N, H)   pre-activation
    a1 = relu(z1)           # (N, H)                              hidden activations
    z2 = a1 @ W2 + b2       # (N, H) @ (H, 1) + (1,)  -> (N, 1)   logit
    p = sigmoid(z2)         # (N, 1)                              P(satisfied | x)
    return p, z2, {"X": X, "z1": z1, "a1": a1, "z2": z2}

# --------------------------------------------------------------------- loss
def bce_from_probs(p, y, eps=1e-12):
    """Textbook form: -mean[ y log p + (1-y) log(1-p) ]. Clipped to avoid log(0)."""
    p = np.clip(p, eps, 1.0 - eps)
    return -np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))

def bce_from_logits(z, y):
    """
    Same quantity computed directly from the logit z, which is numerically stable:
        loss = max(z, 0) - z*y + log(1 + e^{-|z|})
    """
    return np.mean(np.maximum(z, 0.0) - z * y + np.log1p(np.exp(-np.abs(z))))

# ----------------------------------------------------------------- utilities
def standardize(X_train, X_other):
    """Zero mean / unit variance, with statistics from the training set only."""
    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0) + 1e-8
    return (X_train - mu) / sd, (X_other - mu) / sd


# ---------------------------------------------------------------- sanity test
if __name__ == "__main__":
    rng = np.random.default_rng(1)
    N = 1000
    X_raw = rng.uniform(0, 5, size=(N, D))      # stand-in for the real data
    y = (rng.random((N, 1)) < 0.45).astype(float)   # stand-in binary labels
    X, _ = standardize(X_raw, X_raw)

    params = init_params(D, H)
    p, z2, cache = forward(X, params)

    print("shapes  X:", X.shape, " W1:", params["W1"].shape, " b1:", params["b1"].shape,
          " z1:", cache["z1"].shape, " a1:", cache["a1"].shape,
          " W2:", params["W2"].shape, " b2:", params["b2"].shape, " p:", p.shape)
    print("fraction of hidden units active (a1 > 0): %.2f" % (cache["a1"] > 0).mean())
    print("p range: [%.3f, %.3f]" % (p.min(), p.max()))

    l1, l2 = bce_from_probs(p, y), bce_from_logits(z2, y)
    print("loss (probs)  = %.6f" % l1)
    print("loss (logits) = %.6f" % l2)
    print("ln(2)         = %.6f   <- expected scale of loss at initialization" % np.log(2))

    # Check the vectorized forward pass against an explicit per-example loop.
    i = 7
    x = X[i]
    hidden = np.zeros(H)
    for j in range(H):
        s = params["b1"][j]
        for k in range(D):
            s += x[k] * params["W1"][k, j]
        hidden[j] = s if s > 0 else 0.0
    out = params["b2"][0] + sum(hidden[j] * params["W2"][j, 0] for j in range(H))
    p_loop = 1.0 / (1.0 + np.exp(-out))
    print("loop vs matrix p for example %d: %.8f vs %.8f" % (i, p_loop, p[i, 0]))
    assert np.isclose(p_loop, p[i, 0])
    assert np.isclose(l1, l2)
    print("all checks passed")

"""
One-hidden-layer neural network, forward pass for ONE customer at a time,
using NumPy arrays and basic operations only. No ML library code.

Architecture:  x (22,) -> Linear -> ReLU (32 units) -> Linear -> Sigmoid -> p (1,)
Loss:          binary cross-entropy for a single example
"""
import numpy as np

D = 22   # input features
H = 32   # hidden units (free hyperparameter)

def init_params(D, H, seed=0):
    rng = np.random.default_rng(seed)
    return {
        "W1": rng.normal(0.0, np.sqrt(2.0 / D), size=(D, H)),  # (22, 32), He init for ReLU
        "b1": np.zeros(H),                                      # (32,)
        "W2": rng.normal(0.0, np.sqrt(1.0 / H), size=(H, 1)),  # (32, 1), Xavier-style
        "b2": np.zeros(1),                                      # (1,)
    }

def relu(z):
    return np.maximum(0.0, z)

def sigmoid(z):
    """1 / (1 + e^-z), branching on sign so exp() never overflows."""
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    e = np.exp(z[~pos])
    out[~pos] = e / (1.0 + e)
    return out

def standardize(x, mu, sd):
    """Standardize one customer using training-set means and std devs (each shape (22,))."""
    return (x - mu) / (sd + 1e-8)

def forward(x, params):
    """
    x: (22,) standardized feature vector for one customer.
    Returns p (1,), the logit z2 (1,), and a cache for backprop.
    """
    W1, b1, W2, b2 = params["W1"], params["b1"], params["W2"], params["b2"]

    z1 = x @ W1 + b1      # (22,) @ (22, 32) + (32,) -> (32,)  pre-activation
    a1 = relu(z1)         # (32,)                              hidden activations
    z2 = a1 @ W2 + b2     # (32,) @ (32, 1) + (1,)   -> (1,)   logit
    p = sigmoid(z2)       # (1,)                               P(satisfied | x)
    return p, z2, {"x": x, "z1": z1, "a1": a1, "z2": z2}

def bce_from_prob(p, y, eps=1e-12):
    """-[ y log p + (1-y) log(1-p) ] for one example; y is 0 or 1."""
    p = float(np.clip(p[0], eps, 1.0 - eps))
    return -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))

def bce_from_logit(z, y):
    """Same loss computed from the logit, numerically stable."""
    z = float(z[0])
    return max(z, 0.0) - z * y + np.log1p(np.exp(-abs(z)))


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    x_raw = rng.uniform(0, 5, size=D)      # stand-in for one customer's raw features
    mu, sd = np.full(D, 2.5), np.full(D, 1.44)   # stand-ins for training-set statistics
    y = 1.0                                 # stand-in true label

    x = standardize(x_raw, mu, sd)
    params = init_params(D, H)
    p, z2, cache = forward(x, params)

    print("shapes  x:", x.shape, " W1:", params["W1"].shape, " b1:", params["b1"].shape,
          " z1:", cache["z1"].shape, " a1:", cache["a1"].shape,
          " W2:", params["W2"].shape, " b2:", params["b2"].shape, " p:", p.shape)
    print("hidden units active: %d of %d" % ((cache["a1"] > 0).sum(), H))
    print("p = %.6f" % p[0])

    l1, l2 = bce_from_prob(p, y), bce_from_logit(z2, y)
    print("loss (prob)  = %.6f" % l1)
    print("loss (logit) = %.6f" % l2)
    print("-log(p)      = %.6f   <- for y=1 the loss is exactly this" % -np.log(p[0]))

    # Check against explicit loops, with no matrix operations.
    hidden = np.zeros(H)
    for j in range(H):
        s = params["b1"][j]
        for k in range(D):
            s += x[k] * params["W1"][k, j]
        hidden[j] = s if s > 0 else 0.0
    out = params["b2"][0] + sum(hidden[j] * params["W2"][j, 0] for j in range(H))
    p_loop = 1.0 / (1.0 + np.exp(-out))
    print("loop vs matrix p: %.8f vs %.8f" % (p_loop, p[0]))
    assert np.isclose(p_loop, p[0])
    assert np.isclose(l1, l2)
    print("all checks passed")

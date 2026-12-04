"""
Backward pass (gradients) for the one-hidden-layer network in forward_pass.py,
for ONE customer at a time. NumPy arrays and basic operations only.

Row-vector convention, matching the forward pass:
    z1 = x @ W1 + b1      a1 = relu(z1)      z2 = a1 @ W2 + b2      p = sigmoid(z2)
    L  = -[ y log p + (1-y) log(1-p) ]
"""
import numpy as np
from forward_pass import D, H, init_params, forward, bce_from_logit, standardize


def backward(cache, p, y, params):
    """
    cache: dict from forward() holding x (22,), z1 (32,), a1 (32,), z2 (1,)
    p:     (1,) predicted probability;  y: 0 or 1
    Returns gradients with the same shapes as the parameters.
    """
    x, z1, a1 = cache["x"], cache["z1"], cache["a1"]
    W2 = params["W2"]

    # Output layer.  Sigmoid + BCE collapse to a simple error term:
    #   dL/dz2 = dL/dp * dp/dz2 = [(p - y) / (p(1-p))] * [p(1-p)] = p - y
    delta2 = p - y                          # (1,)
    dW2 = np.outer(a1, delta2)              # (32, 1)   dL/dW2[j] = a1[j] * delta2
    db2 = delta2.copy()                     # (1,)

    # Propagate the error to the hidden layer.
    da1 = W2 @ delta2                       # (32,)     dL/da1[j] = W2[j] * delta2
    delta1 = da1 * (z1 > 0)                 # (32,)     ReLU'(z) = 1 if z > 0 else 0
    dW1 = np.outer(x, delta1)               # (22, 32)  dL/dW1[k,j] = x[k] * delta1[j]
    db1 = delta1.copy()                     # (32,)

    return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}


def loss_fn(x, y, params):
    _, z2, _ = forward(x, params)
    return bce_from_logit(z2, y)


def gradient_check(x, y, params, eps=1e-6):
    """Compare analytic gradients with central finite differences, entry by entry."""
    p, _, cache = forward(x, params)
    grads = backward(cache, p, y, params)
    worst = 0.0
    for name in params:
        P, G = params[name], grads[name]
        num = np.zeros_like(P)
        it = np.nditer(P, flags=["multi_index"])
        for _ in it:
            idx = it.multi_index
            old = P[idx]
            P[idx] = old + eps; lp = loss_fn(x, y, params)
            P[idx] = old - eps; lm = loss_fn(x, y, params)
            P[idx] = old
            num[idx] = (lp - lm) / (2 * eps)
        rel = np.max(np.abs(G - num) / (np.abs(G) + np.abs(num) + 1e-12))
        print("  %-2s  max relative error = %.2e" % (name, rel))
        worst = max(worst, rel)
    return worst


def sgd_step(params, grads, lr):
    for name in params:
        params[name] -= lr * grads[name]


def predict_proba(X, params):
    return np.array([forward(x, params)[0][0] for x in X])


if __name__ == "__main__":
    rng = np.random.default_rng(0)

    # ---- 1. gradient check on random examples (both labels) -------------------
    print("Gradient check (analytic vs finite differences):")
    params = init_params(D, H, seed=0)
    for y in (1.0, 0.0):
        x = rng.normal(size=D)
        print(" y =", y)
        worst = gradient_check(x, y, params)
        assert worst < 1e-5
    print("gradient check passed\n")

    # ---- 2. tiny training demo on synthetic data ------------------------------
    # Label = 1 when x0 and x1 have the same sign (an XOR-like rule). A linear model
    # cannot learn this, so success shows the hidden layer + ReLU are doing real work.
    def make_data(n):
        X = rng.normal(size=(n, D))
        y = (X[:, 0] * X[:, 1] > 0).astype(float)
        return X, y

    Xtr, ytr = make_data(4000)
    Xte, yte = make_data(1000)
    params = init_params(D, H, seed=1)
    lr = 0.02

    def evaluate(X, y):
        p = predict_proba(X, params)
        eps = 1e-12
        pc = np.clip(p, eps, 1 - eps)
        loss = -np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc))
        acc = np.mean((p >= 0.5) == (y == 1))
        return loss, acc

    print("Training with SGD, batch size 1, lr = %.3f" % lr)
    print("epoch  train_loss  train_acc  test_loss  test_acc")
    l, a = evaluate(Xtr, ytr); lt, at = evaluate(Xte, yte)
    print("%5d  %10.4f  %9.3f  %9.4f  %8.3f" % (0, l, a, lt, at))
    for epoch in range(1, 21):
        for i in rng.permutation(len(Xtr)):
            p, _, cache = forward(Xtr[i], params)
            grads = backward(cache, p, ytr[i], params)
            sgd_step(params, grads, lr)
        if epoch % 4 == 0:
            l, a = evaluate(Xtr, ytr); lt, at = evaluate(Xte, yte)
            print("%5d  %10.4f  %9.3f  %9.4f  %8.3f" % (epoch, l, a, lt, at))

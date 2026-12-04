"""
Two sanity checks for the from-scratch network (22 -> 32 ReLU -> 1 sigmoid):

  1. Prediction against a simple known case (all-zero parameters).
  2. Comparison with scikit-learn's MLPClassifier using the same architecture.

No expected value is typed in by hand: every reference number is produced when the
file runs, either by Python's own math module or by the library.  scikit-learn is used ONLY as a reference here; the
implementation itself does not depend on it.
"""
import math
import sys
import warnings
import numpy as np

from forward_pass import init_params
from train import forward_batch, backward_batch, bce_logits

results = []

def report(name, ok, detail):
    results.append(ok)
    print("[%s] %s: %s\n" % ("PASS" if ok else "FAIL", name, detail))


# =========================================================== 1. known cases
print("Check 1: prediction against a simple known case\n")

# All weights and biases zero. The output logit is then 0 for every input, so the
# network must predict exactly 0.5, the loss must be ln 2, and the gradients must be zero
# except for the output bias, whose gradient is the mean of (prediction - label).
D, H = 22, 32
zero = {"W1": np.zeros((D, H)), "b1": np.zeros(H), "W2": np.zeros((H, 1)), "b2": np.zeros(1)}
rng = np.random.default_rng(0)
XA = rng.normal(size=(5, D))
yA = np.array([[0.0], [1.0], [0.0], [1.0], [1.0]])
P, Z2, cache = forward_batch(XA, zero)
g = backward_batch(cache, P, yA, zero)
dev_p = np.max(np.abs(P - 0.5))
dev_loss = abs(bce_logits(Z2, yA) - math.log(2))
dev_grad = max(np.max(np.abs(g["W1"])), np.max(np.abs(g["b1"])), np.max(np.abs(g["W2"])),
               np.max(np.abs(g["b2"] - np.mean(0.5 - yA))))
print("  all-zero parameters, 5 random inputs")
print("     max |p - 0.5|          = %.2e" % dev_p)
print("     |loss - ln 2|          = %.2e" % dev_loss)
print("     max gradient deviation = %.2e" % dev_grad)

print()

tol = 1e-12
worst = max(dev_p, dev_loss, dev_grad)
report("1. known case", worst < tol, "largest deviation %.1e (tolerance %.0e)" % (worst, tol))


# ============================================ 2. comparison with scikit-learn
from sklearn.neural_network import MLPClassifier

rng = np.random.default_rng(2)
Xc = rng.normal(size=(200, D))
yc = rng.integers(0, 2, 200)
mine = init_params(D, H, seed=3)
mine["b1"] = rng.normal(0, 0.3, H)                  # nonzero biases so bias paths are exercised
mine["b2"] = rng.normal(0, 0.3, 1)

clf = MLPClassifier(hidden_layer_sizes=(H,), activation="relu", solver="sgd", alpha=0.0,
                    batch_size=32, learning_rate="constant", learning_rate_init=0.1,
                    momentum=0.0, nesterovs_momentum=False, shuffle=False, max_iter=1,
                    tol=0.0, early_stopping=False, warm_start=True, random_state=0)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    clf.fit(Xc, yc)                                  # only to create the model structure
    clf.coefs_ = [mine["W1"].copy(), mine["W2"].copy()]      # overwrite with my weights
    clf.intercepts_ = [mine["b1"].copy(), mine["b2"].copy()]

print("Check 2: comparison with scikit-learn MLPClassifier (22-32-1, ReLU, sigmoid output)\n")
p_mine = forward_batch(Xc, mine)[0].ravel()
p_lib = clf.predict_proba(Xc)[:, 1]
fwd_diff = np.max(np.abs(p_mine - p_lib))
print("  forward pass, same weights, 200 inputs: max |p_mine - p_library| = %.2e" % fwd_diff)

# One epoch of plain SGD from the same weights with the same sequential batches of 32
# (the last batch has fewer examples), then compare the resulting weights.
yc2 = yc.reshape(-1, 1).astype(float)
for s in range(0, len(Xc), 32):
    Pb, _, cb = forward_batch(Xc[s:s + 32], mine)
    gb = backward_batch(cb, Pb, yc2[s:s + 32], mine)
    for k in mine:
        mine[k] -= 0.1 * gb[k]
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    clf.fit(Xc, yc)                                  # warm start: one epoch from my initial weights
lib_after = {"W1": clf.coefs_[0], "W2": clf.coefs_[1], "b1": clf.intercepts_[0], "b2": clf.intercepts_[1]}
w_diff = {k: np.max(np.abs(mine[k] - lib_after[k])) for k in mine}
print("  weights after one epoch of SGD (lr 0.1, batch size 32, no shuffling):")
for k in w_diff:
    print("     %-2s max |mine - library| = %.2e" % (k, w_diff[k]))
print()
report("2. comparison with scikit-learn", fwd_diff < 1e-12 and max(w_diff.values()) < 1e-10,
       "forward pass differs by %.1e; weights after one SGD epoch differ by at most %.1e"
       % (fwd_diff, max(w_diff.values())))

print("ALL CHECKS PASSED" if all(results) else "SOME CHECKS FAILED")
sys.exit(0 if all(results) else 1)

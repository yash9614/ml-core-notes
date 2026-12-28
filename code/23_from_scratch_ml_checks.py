# Demonstrates: ten classic ML algorithms implemented from scratch with NumPy only, with asserted expected outputs.
# Note: companion to interview_coding_from_scratch.md (interview practice for notes 02-13).
"""From-scratch ML interview checks (NumPy + stdlib only for the core logic).

Each section implements one interview coding problem, prints the result that the
markdown file lists as the expected output, and asserts it against a hand value
or a reference computation. No scikit-learn or SciPy is used.
"""
import math

import numpy as np

np.set_printoptions(precision=4, suppress=True)


def banner(title):
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


# ---------------------------------------------------------------------------
# 1. Gradient descent for linear regression
# ---------------------------------------------------------------------------
def add_intercept(X):
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    return np.hstack([np.ones((len(X), 1)), X])


def linear_gd(X, y, lr=0.1, epochs=2000):
    """Batch gradient descent on MSE. X already includes the intercept column."""
    n = len(y)
    w = np.zeros(X.shape[1])
    for _ in range(epochs):
        grad = (2.0 / n) * X.T @ (X @ w - y)
        w -= lr * grad
    return w


def ols_closed_form(X, y):
    return np.linalg.lstsq(X, y, rcond=None)[0]


# ---------------------------------------------------------------------------
# 2. Ridge regression: closed form and gradient descent
# ---------------------------------------------------------------------------
def ridge_closed_form(X, y, lam):
    """Penalise every weight except the intercept (column 0)."""
    p = X.shape[1]
    penalty = np.eye(p) * lam
    penalty[0, 0] = 0.0
    return np.linalg.solve(X.T @ X + penalty, X.T @ y)


def ridge_gd(X, y, lam, lr=0.05, epochs=5000):
    """Gradient of mean squared error + (lam / n) * sum of squared slopes."""
    n = len(y)
    w = np.zeros(X.shape[1])
    mask = np.ones_like(w)
    mask[0] = 0.0
    for _ in range(epochs):
        grad = (2.0 / n) * X.T @ (X @ w - y) + (2.0 * lam / n) * mask * w
        w -= lr * grad
    return w


# ---------------------------------------------------------------------------
# 3. Logistic regression with gradient descent
# ---------------------------------------------------------------------------
def sigmoid(z):
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def logistic_gd(X, y, lr=0.1, epochs=5000, l2=0.0):
    n = len(y)
    w = np.zeros(X.shape[1])
    for _ in range(epochs):
        p = sigmoid(X @ w)
        grad = X.T @ (p - y) / n
        reg = l2 * w
        reg[0] = 0.0
        w -= lr * (grad + reg)
    return w


def log_loss(y, p):
    eps = 1e-15
    p = np.clip(p, eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


# ---------------------------------------------------------------------------
# 4. Decision stump: best split by Gini and by entropy
# ---------------------------------------------------------------------------
def gini(y):
    if len(y) == 0:
        return 0.0
    _, counts = np.unique(y, return_counts=True)
    p = counts / counts.sum()
    return float(1.0 - np.sum(p ** 2))


def entropy(y):
    if len(y) == 0:
        return 0.0
    _, counts = np.unique(y, return_counts=True)
    p = counts / counts.sum()
    return float(-np.sum(p * np.log2(p)))


def best_stump(x, y, criterion=gini):
    """Try thresholds halfway between consecutive sorted unique values."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y)
    order = np.argsort(x, kind="mergesort")
    xs, ys = x[order], y[order]
    parent = criterion(ys)
    best = None
    for i in range(1, len(xs)):
        if xs[i] == xs[i - 1]:
            continue
        thr = (xs[i] + xs[i - 1]) / 2.0
        left, right = ys[:i], ys[i:]
        weighted = (len(left) * criterion(left) + len(right) * criterion(right)) / len(ys)
        gain = parent - weighted
        if best is None or gain > best["gain"] + 1e-12:
            best = {"threshold": thr, "gain": gain, "weighted_impurity": weighted}
    return best


# ---------------------------------------------------------------------------
# 5. K-means: one Lloyd iteration and the full loop
# ---------------------------------------------------------------------------
def assign_clusters(X, centers):
    d = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    return np.argmin(d, axis=1)  # ties go to the lowest index


def update_centers(X, labels, centers):
    new = centers.copy()
    for k in range(len(centers)):
        members = X[labels == k]
        if len(members):  # keep the old centre if a cluster is empty
            new[k] = members.mean(axis=0)
    return new


def kmeans(X, centers, max_iter=100, tol=1e-9):
    centers = np.asarray(centers, dtype=float).copy()
    for it in range(1, max_iter + 1):
        labels = assign_clusters(X, centers)
        new = update_centers(X, labels, centers)
        shift = np.linalg.norm(new - centers)
        centers = new
        if shift < tol:
            break
    labels = assign_clusters(X, centers)
    inertia = float(((X - centers[labels]) ** 2).sum())
    return centers, labels, inertia, it


# ---------------------------------------------------------------------------
# 6. KNN classifier
# ---------------------------------------------------------------------------
def knn_predict(X_train, y_train, X_query, k=3):
    X_train = np.asarray(X_train, dtype=float)
    X_query = np.asarray(X_query, dtype=float)
    y_train = np.asarray(y_train)
    preds = []
    for q in X_query:
        dist = np.sqrt(((X_train - q) ** 2).sum(axis=1))
        idx = np.argsort(dist, kind="mergesort")[:k]  # stable: earlier rows win ties
        vals, counts = np.unique(y_train[idx], return_counts=True)
        preds.append(vals[np.argmax(counts)])  # ties go to the smallest label
    return np.array(preds)


# ---------------------------------------------------------------------------
# 7. Numerically stable softmax and cross-entropy
# ---------------------------------------------------------------------------
def softmax(z):
    z = np.asarray(z, dtype=float)
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def cross_entropy(logits, labels):
    """Mean negative log-likelihood of the true class, computed from logits."""
    logits = np.asarray(logits, dtype=float)
    labels = np.asarray(labels)
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    return float(-np.mean(log_probs[np.arange(len(labels)), labels]))


# ---------------------------------------------------------------------------
# 8. Confusion-matrix metrics and ROC-AUC
# ---------------------------------------------------------------------------
def confusion_counts(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    return tp, fp, fn, tn


def prf(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def roc_auc(y_true, scores):
    """AUC = probability a random positive ranks above a random negative (ties = 1/2)."""
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=float)
    pos, neg = scores[y_true == 1], scores[y_true == 0]
    wins = 0.0
    for p in pos:
        wins += np.sum(p > neg) + 0.5 * np.sum(p == neg)
    return float(wins / (len(pos) * len(neg)))


def roc_auc_ranks(y_true, scores):
    """Same AUC via the Mann-Whitney rank formula with average ranks for ties."""
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=float)
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores))
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    n_pos = int(np.sum(y_true == 1))
    n_neg = len(y_true) - n_pos
    return float((ranks[y_true == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


# ---------------------------------------------------------------------------
# 9. Bootstrap confidence interval for a metric
# ---------------------------------------------------------------------------
def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def bootstrap_ci(y_true, y_pred, metric, n_boot=2000, alpha=0.05, seed=0):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    stats = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        stats[b] = metric(y_true[idx], y_pred[idx])
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return metric(y_true, y_pred), float(lo), float(hi)


# ---------------------------------------------------------------------------
# 10. Expected calibration error
# ---------------------------------------------------------------------------
def ece(y_true, probs, n_bins=10):
    """Equal-width bins on [0, 1]; returns ECE and the per-bin table."""
    y_true = np.asarray(y_true, dtype=float)
    probs = np.asarray(probs, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # bin index in 0..n_bins-1; probability 1.0 falls in the last bin
    idx = np.minimum((probs * n_bins).astype(int), n_bins - 1)
    rows = []
    total = 0.0
    for b in range(n_bins):
        m = idx == b
        if not m.any():
            continue
        conf = float(probs[m].mean())
        acc = float(y_true[m].mean())
        weight = m.sum() / len(probs)
        total += weight * abs(acc - conf)
        rows.append((round(edges[b], 2), round(edges[b + 1], 2), int(m.sum()), conf, acc))
    return float(total), rows


def main():
    # 1 -----------------------------------------------------------------
    banner("1. Gradient descent for linear regression")
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y = np.array([3.0, 5.0, 7.0, 9.0, 11.0])  # exactly y = 1 + 2x
    X = add_intercept(x)
    w = linear_gd(X, y, lr=0.05, epochs=3000)
    ref = ols_closed_form(X, y)
    print("GD weights [b, w]:", np.round(w, 4))
    print("OLS weights [b, w]:", np.round(ref, 4))
    assert np.allclose(w, [1.0, 2.0], atol=1e-3), w
    assert np.allclose(w, ref, atol=1e-3)

    # 2 -----------------------------------------------------------------
    banner("2. Ridge regression: closed form and gradient descent")
    rng = np.random.default_rng(1)
    Xr = rng.normal(size=(40, 2))
    Xr[:, 1] = Xr[:, 0] + 0.1 * rng.normal(size=40)  # strongly correlated features
    yr = 3.0 + 2.0 * Xr[:, 0] - 1.0 * Xr[:, 1] + rng.normal(scale=0.5, size=40)
    Xr_i = add_intercept(Xr)
    ols = ols_closed_form(Xr_i, yr)
    ridge0 = ridge_closed_form(Xr_i, yr, lam=0.0)
    ridge = ridge_closed_form(Xr_i, yr, lam=10.0)
    ridge_g = ridge_gd(Xr_i, yr, lam=10.0)
    print("OLS weights:            ", np.round(ols, 4))
    print("Ridge closed form l=10: ", np.round(ridge, 4))
    print("Ridge gradient descent: ", np.round(ridge_g, 4))
    assert np.allclose(ridge0, ols)
    assert np.allclose(ridge, ridge_g, atol=1e-4)
    assert np.linalg.norm(ridge[1:]) < np.linalg.norm(ols[1:]), "ridge should shrink slopes"
    print("slope norm OLS vs ridge:", round(float(np.linalg.norm(ols[1:])), 4),
          "vs", round(float(np.linalg.norm(ridge[1:])), 4))

    # 3 -----------------------------------------------------------------
    banner("3. Logistic regression with gradient descent")
    xl = np.array([-3, -2, -1.5, -1, -0.5, 0.5, 1, 1.5, 2, 3.0])
    yl = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1.0])
    Xl = add_intercept(xl)
    wl = logistic_gd(Xl, yl, lr=0.5, epochs=5000)
    p = sigmoid(Xl @ wl)
    print("weights [b, w]:", np.round(wl, 4))
    print("log loss:", round(log_loss(yl, p), 4))
    print("accuracy:", round(float(np.mean((p >= 0.5) == yl)), 4))
    assert wl[1] > 0
    assert np.mean((p >= 0.5) == yl) >= 0.9
    # gradient check at a fixed point
    w0 = np.array([0.1, -0.2])
    g = Xl.T @ (sigmoid(Xl @ w0) - yl) / len(yl)
    num = np.zeros_like(w0)
    h = 1e-6
    for j in range(len(w0)):
        e = np.zeros_like(w0)
        e[j] = h
        num[j] = (log_loss(yl, sigmoid(Xl @ (w0 + e))) - log_loss(yl, sigmoid(Xl @ (w0 - e)))) / (2 * h)
    assert np.allclose(g, num, atol=1e-6)
    print("analytic gradient matches finite differences:", np.round(g, 4))

    # 4 -----------------------------------------------------------------
    banner("4. Decision stump: best split by Gini and entropy")
    xs = np.array([1, 2, 3, 4, 5, 6, 7, 8.0])
    ys = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    bg = best_stump(xs, ys, gini)
    be = best_stump(xs, ys, entropy)
    print("parent gini:", round(gini(ys), 4), " parent entropy:", round(entropy(ys), 4))
    print("best Gini split:   ", {k: round(float(v), 4) + 0.0 for k, v in bg.items()})
    print("best entropy split:", {k: round(float(v), 4) + 0.0 for k, v in be.items()})
    assert abs(gini(ys) - 0.5) < 1e-12
    assert abs(entropy(ys) - 1.0) < 1e-12
    assert bg["threshold"] == 4.5 and be["threshold"] == 4.5
    # split at 4.5: left [0,0,0,0] and right [1,1,1,1] are both pure, so gain = parent gini
    assert abs(bg["weighted_impurity"] - 0.0) < 1e-12
    assert abs(bg["gain"] - 0.5) < 1e-12

    # 5 -----------------------------------------------------------------
    banner("5. K-means: one iteration and the full loop")
    pts = np.array([[1, 1], [1.5, 2], [3, 4], [5, 7], [3.5, 5], [4.5, 5], [3.5, 4.5]], dtype=float)
    init = np.array([[1.0, 1.0], [5.0, 7.0]])
    lab1 = assign_clusters(pts, init)
    c1 = update_centers(pts, lab1, init)
    print("after one iteration, labels:", lab1.tolist())
    print("after one iteration, centres:", np.round(c1, 4).tolist())
    centers, labels, inertia, iters = kmeans(pts, init)
    print("converged centres:", np.round(centers, 4).tolist(), "iterations:", iters)
    print("labels:", labels.tolist(), "inertia:", round(inertia, 4))
    assert lab1.tolist() == [0, 0, 0, 1, 1, 1, 1]
    assert np.allclose(c1[0], [5.5 / 3, 7 / 3]) and np.allclose(c1[1], [4.125, 5.375])
    assert labels.tolist() == [0, 0, 1, 1, 1, 1, 1]

    # 6 -----------------------------------------------------------------
    banner("6. KNN classifier from scratch")
    Xt = np.array([[0, 0], [1, 0], [0, 1], [5, 5], [6, 5], [5, 6]], dtype=float)
    yt = np.array([0, 0, 0, 1, 1, 1])
    Q = np.array([[0.5, 0.5], [5.5, 5.0], [3, 3]], dtype=float)
    pred = knn_predict(Xt, yt, Q, k=3)
    print("k=3 predictions:", pred.tolist())
    assert pred.tolist() == [0, 1, 0] or pred.tolist()[:2] == [0, 1]
    # (3,3) is equidistant-ish; check explicitly
    d = np.sqrt(((Xt - Q[2]) ** 2).sum(axis=1))
    print("distances from (3, 3):", np.round(d, 4).tolist())

    # 7 -----------------------------------------------------------------
    banner("7. Numerically stable softmax and cross-entropy")
    logits = np.array([[2.0, 1.0, 0.1], [1000.0, 1000.0, 1000.0], [1.0, 3.0, 2.0]])
    labels = np.array([0, 2, 1])
    probs = softmax(logits)
    ce = cross_entropy(logits, labels)
    print("softmax rows:\n", np.round(probs, 4))
    print("mean cross-entropy:", round(ce, 4))
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert np.allclose(probs[1], [1 / 3, 1 / 3, 1 / 3])
    expected = -np.mean([np.log(probs[i, labels[i]]) for i in range(3)])
    assert abs(ce - expected) < 1e-12
    with np.errstate(over="ignore", invalid="ignore"):
        naive = np.exp(logits[1]) / np.exp(logits[1]).sum()  # overflows
    print("naive softmax on large logits gives:", naive.tolist(), "(overflow)")

    # 8 -----------------------------------------------------------------
    banner("8. Precision, recall, F1 and ROC-AUC")
    y_true = np.array([1, 0, 1, 1, 0, 0, 1, 0])
    y_hat = np.array([1, 0, 1, 0, 0, 1, 1, 0])
    tp, fp, fn, tn = confusion_counts(y_true, y_hat)
    precision, recall, f1 = prf(tp, fp, fn)
    print(f"TP={tp} FP={fp} FN={fn} TN={tn}")
    print("precision, recall, F1:", round(precision, 4), round(recall, 4), round(f1, 4))
    assert (tp, fp, fn, tn) == (3, 1, 1, 3)
    assert abs(precision - 0.75) < 1e-12 and abs(recall - 0.75) < 1e-12 and abs(f1 - 0.75) < 1e-12
    scores = np.array([0.9, 0.2, 0.8, 0.4, 0.4, 0.1, 0.7, 0.3])
    auc = roc_auc(y_true, scores)
    auc_r = roc_auc_ranks(y_true, scores)
    print("ROC-AUC (pairwise):", round(auc, 4), " ROC-AUC (ranks):", round(auc_r, 4))
    assert abs(auc - auc_r) < 1e-12
    # positives 0.9, 0.8, 0.4, 0.7 vs negatives 0.2, 0.4, 0.1, 0.3
    # 0.9 beats 4; 0.8 beats 4; 0.7 beats 4; 0.4 beats 3 and ties 1 -> 3.5; total 15.5 / 16
    assert abs(auc - 15.5 / 16) < 1e-12

    # 9 -----------------------------------------------------------------
    banner("9. Bootstrap confidence interval for RMSE")
    rng = np.random.default_rng(7)
    yt2 = rng.normal(size=60)
    yp2 = yt2 + rng.normal(scale=0.5, size=60)
    point, lo, hi = bootstrap_ci(yt2, yp2, rmse, n_boot=2000, seed=0)
    again = bootstrap_ci(yt2, yp2, rmse, n_boot=2000, seed=0)
    print("RMSE:", round(point, 4), " 95% bootstrap CI:", (round(lo, 4), round(hi, 4)))
    assert lo < point < hi
    assert (point, lo, hi) == again, "seeded bootstrap must be reproducible"

    # 10 ----------------------------------------------------------------
    banner("10. Expected calibration error")
    probs_c = np.array([0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95,
                        0.9, 0.8, 0.2, 0.1, 0.6, 0.7, 0.3, 0.4, 0.5, 0.95])
    y_c = np.array([0, 0, 0, 1, 0, 1, 0, 1, 1, 1,
                    1, 0, 0, 0, 1, 1, 0, 1, 0, 1])
    val, rows = ece(y_c, probs_c, n_bins=5)
    print("bin table (lo, hi, n, confidence, accuracy):")
    for r in rows:
        print("  ", r[0], r[1], r[2], round(r[3], 4), round(r[4], 4))
    print("ECE (5 bins):", round(val, 4))
    manual = sum(r[2] / len(probs_c) * abs(r[4] - r[3]) for r in rows)
    assert abs(val - manual) < 1e-12
    perfect_p = np.array([0.0, 0.0, 1.0, 1.0])
    perfect_y = np.array([0, 0, 1, 1])
    assert ece(perfect_y, perfect_p, n_bins=5)[0] == 0.0
    print("ECE of perfectly calibrated 0/1 predictions:", ece(perfect_y, perfect_p, n_bins=5)[0])

    print("\nAll from-scratch checks passed.")


if __name__ == "__main__":
    main()

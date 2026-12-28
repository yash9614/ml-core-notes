# From-scratch ML coding interview problems

Ten classic machine learning implementations, written with **NumPy and the Python standard library only**. Each problem has a statement, the implementation, the expected output, edge cases and complexity. The complete verification suite is [`code/23_from_scratch_ml_checks.py`](code/23_from_scratch_ml_checks.py): it runs every implementation and asserts the expected outputs.

```bash
python code/23_from_scratch_ml_checks.py
```

Related: [NumPy coding primitives](interview/coding_questions.md) · [short coding questions, round 2](interview/book_ml_questions_round2.md#short-coding-questions) · [coding concepts](notes/13-coding-concepts.md) · [master Q&A index](INTERVIEW_QA_MASTER_INDEX.md).

## Contents

- [1. Gradient descent for linear regression](#1-gradient-descent-for-linear-regression)
- [2. Ridge regression: closed form and gradient descent](#2-ridge-regression-closed-form-and-gradient-descent)
- [3. Logistic regression with gradient descent](#3-logistic-regression-with-gradient-descent)
- [4. Decision stump: best split by Gini and entropy](#4-decision-stump-best-split-by-gini-and-entropy)
- [5. K-means: one iteration and the full loop](#5-k-means-one-iteration-and-the-full-loop)
- [6. KNN classifier from scratch](#6-knn-classifier-from-scratch)
- [7. Numerically stable softmax and cross-entropy](#7-numerically-stable-softmax-and-cross-entropy)
- [8. Precision, recall, F1 and ROC-AUC](#8-precision-recall-f1-and-roc-auc)
- [9. Bootstrap confidence interval for a metric](#9-bootstrap-confidence-interval-for-a-metric)
- [10. Expected calibration error (ECE) and reliability bins](#10-expected-calibration-error-ece-and-reliability-bins)

## 1. Gradient descent for linear regression

**Problem.** Implement batch gradient descent for linear regression with an intercept, using only NumPy. Return the learned weights and show they match the ordinary least-squares solution.

**Data.** `x = [1, 2, 3, 4, 5]`, `y = [3, 5, 7, 9, 11]` (exactly $y = 1 + 2x$), learning rate 0.05, 3000 epochs.

**Implementation.**

```python
import numpy as np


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
```

**Expected output.**

```text
GD weights [b, w]: [1. 2.]
OLS weights [b, w]: [1. 2.]
```

**Edge cases.** Features on very different scales make one learning rate too large for one direction and too small for another: standardise first. A learning rate that is too large diverges (loss grows). Add the intercept column explicitly, or keep a separate bias.

**Complexity.** Time $O(E \cdot n \cdot p)$ for $E$ epochs, $n$ rows and $p$ features; space $O(np)$ for the design matrix. The closed form costs $O(np^2 + p^3)$ and is preferable for small $p$.

## 2. Ridge regression: closed form and gradient descent

**Problem.** Implement ridge regression two ways: the closed form $\hat w = (X^\top X + \lambda I')^{-1} X^\top y$, where $I'$ does not penalise the intercept, and gradient descent on the same objective. Show that with $\lambda = 0$ ridge equals OLS and that both ridge solvers agree.

**Data.** 40 rows, 2 strongly correlated features, target $3 + 2x_1 - x_2 + $ noise, $\lambda = 10$.

**Implementation.**

```python
import numpy as np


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
```

**Expected output.**

```text
OLS weights:             [2.8847 0.1057 1.007 ]
Ridge closed form l=10:  [2.8802 0.4682 0.4821]
Ridge gradient descent:  [2.8802 0.4682 0.4821]
slope norm OLS vs ridge: 1.0125 vs 0.672
```

**Edge cases.** Do not penalise the intercept, otherwise shifting the target changes the slopes. Scale features before penalising. With correlated features OLS splits the weight unevenly (0.11 and 1.01); ridge shares it (0.47 and 0.48). Use `np.linalg.solve`, not an explicit inverse.

**Complexity.** Closed form $O(np^2 + p^3)$; gradient descent $O(E \cdot np)$. For very wide data, gradient methods or coordinate descent scale better.

## 3. Logistic regression with gradient descent

**Problem.** Implement binary logistic regression trained by gradient descent on log loss, with a numerically stable sigmoid. Check the gradient against finite differences.

**Data.** `x = [-3, -2, -1.5, -1, -0.5, 0.5, 1, 1.5, 2, 3]`, `y = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]`, learning rate 0.5, 5000 epochs.

**Implementation.**

```python
import numpy as np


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
```

**Expected output.**

```text
weights [b, w]: [0.     9.7629]
log loss: 0.0015
accuracy: 1.0
analytic gradient matches finite differences: [ 0.0242 -0.9613]
```

**Edge cases.** The naive sigmoid overflows for large negative inputs; compute it by branch. On perfectly separable data the weights keep growing and the loss approaches 0 without reaching a finite optimum, which is why a small L2 penalty is common. Clip probabilities before taking logs.

**Complexity.** Time $O(E \cdot np)$, space $O(np)$.

## 4. Decision stump: best split by Gini and entropy

**Problem.** For one numeric feature, find the threshold that best splits a binary target, once by Gini impurity and once by entropy. Candidate thresholds are midpoints between consecutive distinct sorted values.

**Data.** `x = [1..8]`, `y = [0, 0, 0, 0, 1, 1, 1, 1]`.

**Implementation.**

```python
import numpy as np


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
```

**Expected output.**

```text
parent gini: 0.5  parent entropy: 1.0
best Gini split:    {'threshold': 4.5, 'gain': 0.5, 'weighted_impurity': 0.0}
best entropy split: {'threshold': 4.5, 'gain': 1.0, 'weighted_impurity': 0.0}
```

**Edge cases.** Skip thresholds between equal feature values. Weight child impurities by the number of rows. Handle empty input in the impurity functions. Ties can be broken by the first or smallest threshold; state your rule.

**Complexity.** Sorting costs $O(n \log n)$; scanning all thresholds naively is $O(n^2)$, or $O(n)$ after sorting with running class counts. Space $O(n)$.

## 5. K-means: one iteration and the full loop

**Problem.** Implement Lloyd's algorithm: assign each point to the nearest centroid, recompute centroids as means, and repeat until the centroids stop moving. Report the result after one iteration and at convergence.

**Data.** 7 points `[[1,1],[1.5,2],[3,4],[5,7],[3.5,5],[4.5,5],[3.5,4.5]]`, initial centroids `[1,1]` and `[5,7]`.

**Implementation.**

```python
import numpy as np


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
```

**Expected output.**

```text
after one iteration, labels: [0, 0, 0, 1, 1, 1, 1]
after one iteration, centres: [[1.8333, 2.3333], [4.125, 5.375]]
converged centres: [[1.25, 1.5], [3.9, 5.1]] iterations: 3
labels: [0, 0, 1, 1, 1, 1, 1] inertia: 8.525
```

**Edge cases.** An empty cluster: keep its previous centroid (or re-seed it). Ties in distance: assign to the lowest index. Results depend on initialisation, so use k-means++ or several restarts. Scale features first.

**Complexity.** Each iteration is $O(nkd)$ for $k$ clusters in $d$ dimensions; space $O(nk)$ for the distance matrix as written (or $O(n + k)$ if computed per cluster).

## 6. KNN classifier from scratch

**Problem.** Implement a K-nearest-neighbours classifier with Euclidean distance and majority vote.

**Data.** Training points `(0,0), (1,0), (0,1)` labelled 0 and `(5,5), (6,5), (5,6)` labelled 1; queries `(0.5,0.5), (5.5,5), (3,3)`; $k = 3$.

**Implementation.**

```python
import numpy as np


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
```

**Expected output.**

```text
k=3 predictions: [0, 1, 0]
distances from (3, 3): [4.2426, 3.6056, 3.6056, 2.8284, 3.6056, 3.6056]
```

**Edge cases.** The query `(3, 3)` has `(5,5)` as nearest (label 1) but the next neighbours are mostly label 0, so the vote is 0: show that you check distances rather than guessing. Define tie-breaking for equal votes (odd $k$ for binary classes helps). Scale features. $k$ larger than $n$ must be rejected.

**Complexity.** Brute force prediction is $O(n d + n \log n)$ per query with a full sort (or $O(nd + n)$ with partial selection); space $O(nd)$ to store the training set.

## 7. Numerically stable softmax and cross-entropy

**Problem.** Implement softmax that does not overflow, and the mean cross-entropy loss from logits and integer class labels.

**Data.** Logits `[[2, 1, 0.1], [1000, 1000, 1000], [1, 3, 2]]`, labels `[0, 2, 1]`.

**Implementation.**

```python
import numpy as np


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
```

**Expected output.**

```text
softmax rows:
 [[0.659  0.2424 0.0986]
 [0.3333 0.3333 0.3333]
 [0.09   0.6652 0.2447]]
mean cross-entropy: 0.6411
naive softmax on large logits gives: [nan, nan, nan] (overflow)
```

**Edge cases.** Subtract the row maximum before exponentiating; softmax is unchanged by a constant shift. Compute log-probabilities directly (log-softmax) instead of `log(softmax(...))` to avoid `log(0)`.

**Complexity.** Time $O(nc)$ for $c$ classes, space $O(nc)$.

## 8. Precision, recall, F1 and ROC-AUC

**Problem.** From true labels and predicted labels compute the confusion-matrix counts, precision, recall and F1. From true labels and scores compute ROC-AUC, both by pairwise comparisons and by the rank formula, handling ties.

**Data.** `y_true = [1,0,1,1,0,0,1,0]`, `y_pred = [1,0,1,0,0,1,1,0]`, `scores = [0.9, 0.2, 0.8, 0.4, 0.4, 0.1, 0.7, 0.3]`.

**Implementation.**

```python
import numpy as np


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
```

**Expected output.**

```text
TP=3 FP=1 FN=1 TN=3
precision, recall, F1: 0.75 0.75 0.75
ROC-AUC (pairwise): 0.9688  ROC-AUC (ranks): 0.9688
```

**Edge cases.** Return 0 when a denominator is zero (no predicted positives, or no actual positives). A tie between a positive and a negative score counts as half a win. AUC is undefined if one class is absent.

**Complexity.** Confusion counts $O(n)$. Pairwise AUC $O(n_+ n_-)$; rank AUC $O(n \log n)$. Space $O(n)$.

## 9. Bootstrap confidence interval for a metric

**Problem.** Estimate a 95% confidence interval for a model's RMSE by resampling the test rows with replacement and recomputing the metric.

**Data.** 60 synthetic test rows, predictions = truth + noise of SD 0.5, 2000 bootstrap resamples, seed 0.

**Implementation.**

```python
import numpy as np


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
```

**Expected output.**

```text
RMSE: 0.4206  95% bootstrap CI: (0.3417, 0.4989)
```

**Edge cases.** Resample rows (pairs of true and predicted values) together. Set a seed for reproducibility. Percentile intervals are approximate and can be biased for small $n$ or bounded metrics; for classification metrics, a resample can contain one class only.

**Complexity.** Time $O(B \cdot n)$ for $B$ resamples, space $O(B + n)$.

## 10. Expected calibration error (ECE) and reliability bins

**Problem.** Compute ECE with equal-width bins: bin predicted probabilities, and average the absolute gap between mean confidence and observed accuracy, weighted by bin size. Return the reliability table too.

**Data.** 20 predictions and outcomes (listed in [`code/23`](code/23_from_scratch_ml_checks.py)), 5 bins.

**Implementation.**

```python
import numpy as np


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
```

**Expected output.**

```text
bin table (lo, hi, n, confidence, accuracy):
   0.0 0.2 3 0.1 0.0
   0.2 0.4 4 0.275 0.25
   0.4 0.6 4 0.475 0.5
   0.6 0.8 4 0.675 0.75
   0.8 1.0 5 0.89 0.8
ECE (5 bins): 0.0625
ECE of perfectly calibrated 0/1 predictions: 0.0
```

**Edge cases.** Probability exactly 1.0 must fall in the last bin. Skip empty bins. ECE depends on the number of bins, so report it. Perfectly confident wrong predictions give ECE equal to the error rate.

**Complexity.** Time $O(n + B)$, space $O(n + B)$.


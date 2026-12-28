# Demonstrates: numerical checks for claims in the 2020 interview Q&A compilation.
# Note: interview/interview_qa_2020_pdf.md
"""Checks for claims used in interview/interview_qa_2020_pdf.md
(questions drawn from a 2020 data science interview Q&A compilation).

All data are synthetic or built-in, so the script runs offline in a few seconds.

  1. Entropy of the target [0, 0, 0, 1, 1, 1, 1, 1]
  2. Confusion-matrix metrics, and accuracy vs F1 / recall on imbalanced data
  3. AUROC equals the probability that a random positive ranks above a random negative
  4. Bias-variance trade-off as model complexity grows (polynomial degree)
  5. Learning curves: high bias vs high variance
  6. Euclidean vs Manhattan distance
  7. Box-Cox transform of a skewed variable
  8. Association rules: support, confidence, lift
  9. Item-based collaborative filtering with cosine similarity
 10. Random forest: more trees do not cause overfitting; tree depth does
 11. Ridge vs Lasso with correlated features
 12. Batch, mini-batch and stochastic gradient descent
"""
import math
import numpy as np

rng = np.random.default_rng(0)

print("--- 1. Entropy of [0, 0, 0, 1, 1, 1, 1, 1]")
y = np.array([0, 0, 0, 1, 1, 1, 1, 1])
p1 = (y == 1).mean(); p0 = 1 - p1
H = -(p1 * math.log2(p1) + p0 * math.log2(p0))
print(f"p(1) = {p1:.3f}, p(0) = {p0:.3f}, entropy = {H:.4f} bits")
assert abs(H - 0.9544) < 1e-3

print("--- 2. Imbalanced cancer-style data: 96% accuracy can hide a useless model")
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, balanced_accuracy_score
n = 1000
truth = np.r_[np.zeros(960, int), np.ones(40, int)]          # 4% positive
always_negative = np.zeros(n, int)
# a model that finds 30 of 40 positives and raises 20 false alarms
good = np.r_[np.r_[np.ones(20, int), np.zeros(940, int)], np.r_[np.ones(30, int), np.zeros(10, int)]]
for name, pred in [("always 'no cancer'", always_negative), ("a real model", good)]:
    tn, fp, fn, tp = confusion_matrix(truth, pred).ravel()
    print(f"{name:20s} TN={tn} FP={fp} FN={fn} TP={tp} | accuracy={accuracy_score(truth, pred):.3f} "
          f"recall={recall_score(truth, pred):.3f} precision={precision_score(truth, pred, zero_division=0):.3f} "
          f"F1={f1_score(truth, pred):.3f} balanced acc={balanced_accuracy_score(truth, pred):.3f}")
assert accuracy_score(truth, always_negative) == 0.96

print("--- 3. AUROC as a ranking probability")
from sklearn.metrics import roc_auc_score
scores = np.r_[rng.normal(0, 1, 960), rng.normal(1.5, 1, 40)]
auc = roc_auc_score(truth, scores)
pos, neg = scores[truth == 1], scores[truth == 0]
pair = np.mean([(p > q) + 0.5 * (p == q) for p in pos for q in neg])
print(f"roc_auc_score = {auc:.4f}; share of (positive, negative) pairs ranked correctly = {pair:.4f}")
assert abs(auc - pair) < 1e-9
# AUROC of a constant-score model is 0.5 even if accuracy is 96%
print(f"AUROC of the always-negative model = {roc_auc_score(truth, always_negative):.2f}")

print("--- 4. Bias-variance trade-off vs polynomial degree")
def f(x):
    return np.sin(1.5 * x)
grid = np.linspace(-3, 3, 60)
truth_grid = f(grid)
print("degree | bias^2 | variance | noise | total error")
from numpy.polynomial import polynomial as P
for deg in [1, 2, 3, 5, 7, 9]:
    preds = []
    for _ in range(200):
        x = rng.uniform(-3, 3, 30)
        yy = f(x) + rng.normal(0, 0.3, 30)
        coef = np.polynomial.legendre.legfit(x, yy, deg)   # stable basis
        preds.append(np.polynomial.legendre.legval(grid, coef))
    preds = np.array(preds)
    mean_pred = preds.mean(0)
    bias2 = np.mean((mean_pred - truth_grid) ** 2)
    var = np.mean(preds.var(0))
    print(f"{deg:6d} | {bias2:6.3f} | {var:8.3f} | {0.09:5.2f} | {bias2 + var + 0.09:6.3f}")

print("--- 5. Learning curves")
from sklearn.model_selection import learning_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression
X = rng.uniform(-3, 3, 300)[:, None]
yt = f(X[:, 0]) + rng.normal(0, 0.3, 300)
for name, deg in [("degree 1 (high bias)", 1), ("degree 12 (high variance)", 12)]:
    model = make_pipeline(PolynomialFeatures(deg), StandardScaler(), LinearRegression())
    sizes, tr, va = learning_curve(model, X, yt, train_sizes=np.linspace(0.05, 1.0, 6), cv=5,
                                   scoring="neg_mean_squared_error")
    for k in (0, len(sizes) - 1):
        print(f"{name}: {sizes[k]:3d} training rows -> train MSE {(-tr[k].mean()):8.3f}, validation MSE {(-va[k].mean()):8.3f}")

print("--- 6. Distances between (1, 3) and (2, 5)")
a, b = np.array([1.0, 3.0]), np.array([2.0, 5.0])
print(f"Euclidean = {np.linalg.norm(a - b):.4f}; Manhattan = {np.abs(a - b).sum():.1f}")
assert abs(np.linalg.norm(a - b) - math.sqrt(5)) < 1e-12

print("--- 7. Box-Cox on a right-skewed variable")
from scipy import stats
v = rng.lognormal(0, 0.8, 2000)
vt, lam = stats.boxcox(v)
print(f"skew before = {stats.skew(v):.2f}, after Box-Cox (lambda = {lam:.2f}) = {stats.skew(vt):.2f}")

print("--- 8. Association rules on 10 baskets")
baskets = [
    {"apple", "banana", "grape"}, {"apple", "banana"}, {"apple", "grape"}, {"banana", "grape"},
    {"apple", "banana", "grape"}, {"orange", "apple", "grape"}, {"orange"}, {"apple", "banana", "grape"},
    {"banana"}, {"apple", "grape", "orange"},
]
N = len(baskets)
def support(items):
    return sum(items <= b for b in baskets) / N
A, C = {"apple", "banana"}, {"grape"}
sup_ac, sup_a, sup_c = support(A | C), support(A), support(C)
conf = sup_ac / sup_a
lift = conf / sup_c
print(f"support(apple,banana,grape)={sup_ac:.2f} support(apple,banana)={sup_a:.2f} support(grape)={sup_c:.2f}")
print(f"rule apple,banana => grape: confidence={conf:.2f}, lift={lift:.2f}")
# if a rule is frequent, every subset is frequent (the 'downward closure' property)
assert support({"grape", "apple"}) >= sup_ac

print("--- 9. Item-based collaborative filtering (cosine similarity)")
R = np.array([  # rows = users, columns = items; 0 = not rated
    [5, 4, 0, 1],
    [4, 5, 0, 1],
    [1, 0, 5, 4],
    [0, 1, 4, 5],
    [5, 0, 1, 0],
], float)
items = ["A", "B", "C", "D"]
def cos(u, v):
    return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))
for j in range(4):
    sims = [cos(R[:, 1], R[:, j]) if j != 1 else 1.0 for j in range(4)]
    print(f"cosine(B, {items[j]}) = {sims[j]:.3f}")
# predict user 5's rating for B from similar items the user rated
u = 4
num = den = 0.0
for j in [0, 2, 3]:
    if R[u, j] > 0:
        s = cos(R[:, 1], R[:, j]); num += s * R[u, j]; den += abs(s)
print(f"predicted rating of user 5 for item B = {num / den:.2f}")

print("--- 10. Random forest: number of trees vs depth")
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
Xc, yc = make_classification(n_samples=600, n_features=20, n_informative=6, flip_y=0.1, random_state=1)
Xtr, Xte, ytr, yte = train_test_split(Xc, yc, test_size=0.4, random_state=1, stratify=yc)
for n_trees, depth in [(10, None), (200, None), (200, 2)]:
    rf = RandomForestClassifier(n_estimators=n_trees, max_depth=depth, random_state=1).fit(Xtr, ytr)
    print(f"trees={n_trees:3d} max_depth={str(depth):4s}: train acc={rf.score(Xtr, ytr):.3f} test acc={rf.score(Xte, yte):.3f}")

print("--- 11. Ridge vs Lasso with two correlated features")
from sklearn.linear_model import Ridge, Lasso
x1 = rng.normal(size=200)
x2 = x1 + rng.normal(0, 0.05, 200)
x3 = rng.normal(size=200)
Xr = np.c_[x1, x2, x3]
yr = 3 * x1 + 0.0 * x3 + rng.normal(0, 0.5, 200)
print("Ridge coefs:", Ridge(alpha=1.0).fit(Xr, yr).coef_.round(3))
print("Lasso coefs:", Lasso(alpha=0.1).fit(Xr, yr).coef_.round(3))

print("--- 12. Batch vs mini-batch vs stochastic gradient descent")
Xg = np.c_[np.ones(500), rng.normal(size=(500, 2))]
wg = np.array([1.0, 2.0, -3.0])
yg = Xg @ wg + rng.normal(0, 0.1, 500)
for name, bs in [("batch", 500), ("mini-batch 32", 32), ("stochastic", 1)]:
    w = np.zeros(3); lr = 0.01 if bs == 1 else 0.1; updates = 0   # smaller step for noisy single-row updates
    g = np.random.default_rng(3)
    for epoch in range(60):
        idx = g.permutation(500)
        for s in range(0, 500, bs):
            b = idx[s:s + bs]
            grad = Xg[b].T @ (Xg[b] @ w - yg[b]) / len(b)
            w -= lr * grad; updates += 1
    print(f"{name:14s}: updates={updates:5d}  w={w.round(3)}  MSE={np.mean((Xg @ w - yg) ** 2):.4f}")
print("true w =", wg)

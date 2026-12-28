# Demonstrates: worked examples from the reference course, recomputed from scratch and checked against libraries.
# Note: notes 02-04 and 07-11
"""Worked examples taken from the Krish Naik ML course materials in
yash9614/Nrish_Karik_SataDience/ML (handwritten PDFs and practical notebooks),
recomputed from scratch and checked against scikit-learn / SciPy where possible.

Sections:
  1. Gradient descent by hand on three points (simple linear regression PDF)
  2. Play-tennis decision tree: entropy, information gain (root split)
  3. Regression tree: variance reduction
  4. AdaBoost first round: weighted error, stump weight, updated sample weights
  5. XGBoost classifier: similarity score and gain of the first split
  6. Silhouette score by hand
  7. Isolation Forest anomaly score by hand
  8. SVM: functional vs geometric margin, hard-margin optimum on 4 points
  9. PCA: the geometric projection view (variance of projections)
 10. Practical-notebook patterns: feature counts, correlation filter, class weights
"""
import math
import numpy as np

np.set_printoptions(precision=4, suppress=True)

print("--- 1. Gradient descent, 3 points on the line y = x (theta0 = 0)")
x = np.array([1.0, 2.0, 3.0]); y = x.copy(); m = len(x)


def J(t1):
    return np.sum((t1 * x - y) ** 2) / (2 * m)


def grad(t1):
    return np.sum((t1 * x - y) * x) / m


for t1 in (0.0, 0.5, 1.0):
    print(f"theta1={t1}: J={J(t1):.4f}  dJ/dtheta1={grad(t1):.4f}")
t1, alpha = 0.0, 0.1
for step in range(1, 6):
    t1 -= alpha * grad(t1)
    if step <= 3 or step == 5:
        print(f"step {step}: theta1={t1:.4f}  J={J(t1):.5f}")
while abs(grad(t1)) > 1e-6:
    t1 -= alpha * grad(t1)
print(f"converged: theta1={t1:.5f} (true slope 1)")

print("--- 2. Play tennis (14 days): entropy and information gain of Outlook")
# Outlook -> (Yes, No) counts, from the standard 14-row table used in the course
tab = {"Sunny": (2, 3), "Overcast": (4, 0), "Rain": (3, 2)}


def H(yes, no):
    n = yes + no
    return -sum((c / n) * math.log2(c / n) for c in (yes, no) if c)


yes = sum(v[0] for v in tab.values()); no = sum(v[1] for v in tab.values())
hs = H(yes, no)
weighted = sum((a + b) / 14 * H(a, b) for a, b in tab.values())
print(f"root: {yes} yes / {no} no, H={hs:.4f}")
for k, (a, b) in tab.items():
    print(f"  {k:8s}: {a} yes / {b} no, H={H(a, b):.4f}")
print(f"IG(Outlook) = {hs:.4f} - {weighted:.4f} = {hs - weighted:.4f}")

print("--- 3. Regression tree: variance reduction")
sal = np.array([40, 42, 52, 60, 56.0])


def var_pop(a):
    return float(np.mean((a - np.mean(a)) ** 2))


root = var_pop(sal)
best = None
for t in (np.sort(sal)[:-1] + np.sort(sal)[1:]) / 2:
    L, R = sal[sal <= t], sal[sal > t]
    red = root - (len(L) * var_pop(L) + len(R) * var_pop(R)) / len(sal)
    print(f"split <= {t:5.1f}: left {L.tolist()} right {R.tolist()}  variance reduction = {red:.3f}")
    if best is None or red > best[0]:
        best = (red, t)
print(f"root variance = {root:.3f}; best split <= {best[1]} with reduction {best[0]:.3f}")
from sklearn.tree import DecisionTreeRegressor
order = np.array([1, 2, 3, 5, 4.0]).reshape(-1, 1)   # the feature values, ranked
stump = DecisionTreeRegressor(max_depth=1).fit(order, sal)
print(f"sklearn stump on the ranked feature splits at threshold {stump.tree_.threshold[0]:.1f} (between ranks 2 and 3, i.e. values 42 and 52)")
assert abs(stump.tree_.threshold[0] - 2.5) < 1e-9

print("--- 4. AdaBoost, first round")
w = np.full(8, 1 / 8)
wrong = np.array([False, False, True, False, True, False, False, False])
err = w[wrong].sum()
alpha = 0.5 * math.log((1 - err) / err)
w2 = w * np.exp(np.where(wrong, alpha, -alpha)); w2 /= w2.sum()
print(f"2 of 8 wrong: error={err:.3f}  alpha={alpha:.4f}")
print(f"weights after update: correct rows {w2[~wrong][0]:.4f}, wrong rows {w2[wrong][0]:.4f}, sum={w2.sum():.3f}")

print("--- 5. XGBoost classifier: similarity and gain (lambda=0)")
# labels of a candidate node, base prediction p0 = 0.5 (log-odds 0)
labels = np.array([1, 0, 1, 1, 0, 1, 0, 0])
p0 = 0.5
g = labels - p0            # gradient of log loss
h = p0 * (1 - p0)          # hessian
sim = lambda idx: g[idx].sum() ** 2 / (h * len(idx))
root_idx = np.arange(len(labels)); left = np.array([0, 2, 3, 5]); right = np.array([1, 4, 6, 7])
print(f"root similarity = {sim(root_idx):.4f}; left(4 rows, 4 positives)={sim(left):.4f}; right(4 rows, 0 positives)={sim(right):.4f}")
print(f"gain = {sim(left):.4f} + {sim(right):.4f} - {sim(root_idx):.4f} = {sim(left) + sim(right) - sim(root_idx):.4f}")
print(f"leaf output value = G / (H + lambda) for the left leaf: {g[left].sum() / (h * len(left)):.3f}")
mixed_left = np.array([0, 1, 2, 3]); mixed_right = np.array([4, 5, 6, 7])
print(f"a weaker split (left has 3 of 4 positive): gain = {sim(mixed_left) + sim(mixed_right) - sim(root_idx):.4f}")

print("--- 6. Silhouette by hand, 1-D points")
pts = np.array([1.0, 2.0, 3.0, 10.0, 11.0, 12.0]); lab = np.array([0, 0, 0, 1, 1, 1])
s = []
for i in range(len(pts)):
    same = [j for j in range(len(pts)) if lab[j] == lab[i] and j != i]
    a = np.mean([abs(pts[i] - pts[j]) for j in same])
    other = [j for j in range(len(pts)) if lab[j] != lab[i]]
    b = np.mean([abs(pts[i] - pts[j]) for j in other])
    s.append((b - a) / max(a, b))
    print(f"point {pts[i]:4.1f}: a={a:.3f} b={b:.3f} s={s[-1]:.3f}")
from sklearn.metrics import silhouette_score
print(f"mean silhouette = {np.mean(s):.4f}; sklearn = {silhouette_score(pts.reshape(-1, 1), lab):.4f}")
assert abs(np.mean(s) - silhouette_score(pts.reshape(-1, 1), lab)) < 1e-9

print("--- 7. Isolation Forest anomaly score")
def c(n):
    Hn = np.log(n - 1) + 0.5772156649
    return 2 * Hn - 2 * (n - 1) / n
n = 256
print(f"c({n}) = {c(n):.3f}")
for depth in (3, 6, 10, 14):
    print(f"average path length {depth:2d}: score = {2 ** (-depth / c(n)):.3f}" + ("  (short path -> anomaly, score near 1)" if depth <= 4 else ""))

print("--- 8. SVM margins on 4 points")
Xp = np.array([[2.0, 2.0], [3.0, 3.0], [-2.0, -2.0], [-3.0, -1.0]]); yp = np.array([1, 1, -1, -1])
from sklearn.svm import SVC
svc = SVC(kernel="linear", C=1e6).fit(Xp, yp)
w = svc.coef_[0]; b = svc.intercept_[0]
print(f"w={w}, b={b:.3f}; margin width 2/||w|| = {2 / np.linalg.norm(w):.3f}")
for xi, yi in zip(Xp, yp):
    func = yi * (w @ xi + b)
    print(f"point {xi.tolist()} y={yi:+d}: functional margin={func:.3f} geometric margin={func / np.linalg.norm(w):.3f}")
print("support vectors:", Xp[svc.support_].tolist())
# closed form check: the closest opposite points (2,2) and (-2,-2) are 4*sqrt(2) apart
print(f"distance between (2,2) and (-2,-2) = {np.linalg.norm(np.array([2, 2]) - np.array([-2, -2])):.3f}")

print("--- 9. PCA: variance of the projection")
P = np.array([[2, 1], [4, 3], [6, 5], [8, 8], [10, 8.]]); Pc = P - P.mean(0)
S = Pc.T @ Pc / 4
vals, vecs = np.linalg.eigh(S); vals, vecs = vals[::-1], vecs[:, ::-1]
for ang in (0, 30, 45, 60, 90):
    u = np.array([math.cos(math.radians(ang)), math.sin(math.radians(ang))])
    print(f"direction {ang:2d} deg: variance of projection = {u @ S @ u:.3f}")
print(f"best direction {np.round(vecs[:, 0] * np.sign(vecs[0, 0]), 3)}, variance {vals[0]:.3f}")

print("--- 10. Practical-notebook patterns")
import pandas as pd
rng = np.random.default_rng(0)
df = pd.DataFrame({"a": rng.normal(size=300)})
df["b"] = df.a + rng.normal(0, 0.3, 300); df["c"] = rng.normal(size=300); df["d"] = 0.5 * df.c + rng.normal(0, 0.5, 300)
corr = df.corr().abs()
drop = set()
for i in range(len(corr.columns)):
    for j in range(i):
        if corr.iloc[i, j] > 0.85:
            drop.add(corr.columns[i])
print("correlation filter (threshold 0.85) drops:", sorted(drop))

classes = pd.Series(["Basic", "Standard", "Standard", "Deluxe", "Basic", "King"])
print("one-hot columns for a 4-level factor:", pd.get_dummies(classes).shape[1], "(regression with intercept uses 3)")
y_imb = np.r_[np.zeros(95), np.ones(5)]
n0, n1 = (y_imb == 0).sum(), (y_imb == 1).sum()
print(f"'balanced' class weights: class0={len(y_imb) / (2 * n0):.3f} class1={len(y_imb) / (2 * n1):.3f}")
from sklearn.utils.class_weight import compute_class_weight
print("sklearn:", compute_class_weight("balanced", classes=np.array([0, 1]), y=y_imb).round(3).tolist())

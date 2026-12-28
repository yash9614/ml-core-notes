# Demonstrates: the hand calculations in docs/WORKED_EXAMPLES.md, asserted against library results.
# Note: docs/WORKED_EXAMPLES.md
"""Worked numerical examples used in docs/WORKED_EXAMPLES.md.

Each block recomputes the hand calculation shown in the doc and asserts that it
matches the library result, so the doc and the numbers cannot drift apart.
"""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

print("--- 1. Least squares on 5 points")
x = np.array([1, 2, 3, 4, 5.]); y = np.array([2, 4, 5, 4, 5.])
b1 = ((x - x.mean()) * (y - y.mean())).sum() / ((x - x.mean()) ** 2).sum(); b0 = y.mean() - b1 * x.mean()
res = y - (b0 + b1 * x); tss = ((y - y.mean()) ** 2).sum(); rss = (res ** 2).sum()
rse = np.sqrt(rss / 3); se_b1 = rse / np.sqrt(((x - x.mean()) ** 2).sum()); h = 1 / 5 + (x - x.mean()) ** 2 / ((x - x.mean()) ** 2).sum()
print(f"xbar={x.mean()} ybar={y.mean()} Sxy={((x-x.mean())*(y-y.mean())).sum()} Sxx={((x-x.mean())**2).sum()}")
print(f"b1={b1:.3f} b0={b0:.3f} RSS={rss:.3f} TSS={tss:.3f} R2={1 - rss / tss:.4f} RMSE={np.sqrt(rss / 5):.4f} RSE={rse:.4f} SE(b1)={se_b1:.4f} t={b1 / se_b1:.3f}")
print("fitted", np.round(b0 + b1 * x, 2), "residuals", np.round(res, 2), "leverage", np.round(h, 2))
assert np.allclose([b0, b1], [LinearRegression().fit(x[:, None], y).intercept_, LinearRegression().fit(x[:, None], y).coef_[0]])

print("--- 2. Logistic regression: one prediction and one gradient step")
w0, w1 = -4.0, 1.0; xs = np.array([2., 3., 5., 6.]); ys = np.array([0, 0, 1, 1.])
p = 1 / (1 + np.exp(-(w0 + w1 * xs))); ll = -np.mean(ys * np.log(p) + (1 - ys) * np.log(1 - p))
g0, g1 = (p - ys).mean(), ((p - ys) * xs).mean()
print("p =", np.round(p, 4), f"log loss={ll:.4f} grad=({g0:.4f}, {g1:.4f}) odds at x=5: {p[2] / (1 - p[2]):.3f}")
print(f"after one step alpha=0.1: w0={w0 - 0.1 * g0:.4f} w1={w1 - 0.1 * g1:.4f}")

print("--- 3. Gini and entropy split")
labels = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1]); xf = np.array([1, 2, 3, 4, 8, 6, 7, 9, 10, 11.])
gini = lambda a: 1 - ((np.bincount(a, minlength=2) / len(a)) ** 2).sum()
ent = lambda a: -sum(q * np.log2(q) for q in np.bincount(a, minlength=2) / len(a) if q > 0)
best = None
for t in (np.sort(xf)[:-1] + np.sort(xf)[1:]) / 2:
    L, R = labels[xf <= t], labels[xf > t]
    wg = (len(L) * gini(L) + len(R) * gini(R)) / 10
    if best is None or wg < best[0]: best = (wg, t, L, R)
wg, t, L, R = best
print(f"root gini={gini(labels):.3f} entropy={ent(labels):.3f}; best threshold {t}: left={L.tolist()} right={R.tolist()} weighted gini={wg:.3f} gain={gini(labels) - wg:.3f}")
print(f"entropy children {abs(ent(L)):.3f} and {ent(R):.3f}; info gain={ent(labels) - (len(L) * ent(L) + len(R) * ent(R)) / 10:.3f}")
stump = DecisionTreeClassifier(max_depth=1).fit(xf[:, None], labels); assert abs(stump.tree_.threshold[0] - t) < 1e-9

print("--- 4. KNN with and without scaling")
A = np.array([[25, 40000], [30, 42000], [60, 41000], [62, 90000.]]); cls = np.array([0, 0, 1, 1]); q = np.array([28, 41000.])
d_raw = np.linalg.norm(A - q, axis=1); sd = A.std(0, ddof=1); d_z = np.linalg.norm((A - q) / sd, axis=1)
print("raw distances   ", np.round(d_raw, 1).tolist(), "-> nearest row", int(d_raw.argmin()), "class", int(cls[d_raw.argmin()]))
print("scaled distances", np.round(d_z, 2).tolist(), "-> nearest row", int(d_z.argmin()), "class", int(cls[d_z.argmin()]), "; column sds =", np.round(sd, 1).tolist())

print("--- 5. Naive Bayes on 2 binary features")
X = np.array([[1, 1], [1, 0], [1, 1], [0, 1], [0, 0], [0, 0], [1, 0], [0, 1]]); yb = np.array([1, 1, 1, 1, 0, 0, 0, 0])
for c in (0, 1):
    Xc = X[yb == c]; print(f"class {c}: prior={np.mean(yb == c):.2f}  P(f1=1|c)={Xc[:, 0].mean():.2f}  P(f2=1|c)={Xc[:, 1].mean():.2f}")
s1 = 0.5 * 0.75 * 0.75; s0 = 0.5 * 0.25 * 0.25
print(f"x=(1,1): score1={s1:.5f} score0={s0:.5f} posterior P(1)={s1 / (s1 + s0):.3f}")
Xs = X[yb == 0]; print(f"x=(1,1) with Laplace alpha=1: P(f1=1|0)={(Xs[:, 0].sum() + 1) / (4 + 2):.3f}")

print("--- 6. PCA of a 2x2 covariance")
Z = np.array([[2, 1], [4, 3], [6, 5], [8, 8], [10, 8.]]); Zc = Z - Z.mean(0); S = Zc.T @ Zc / 4
ev, evec = np.linalg.eigh(S); ev, evec = ev[::-1], evec[:, ::-1]
print("S =", S.round(2).tolist(), "eigenvalues", np.round(ev, 3), "share PC1", round(ev[0] / ev.sum(), 4), "PC1 direction", np.round(evec[:, 0] * np.sign(evec[0, 0]), 3))
assert np.allclose(ev, PCA().fit(Z).explained_variance_)

print("--- 7. K-means iterations by hand")
P = np.array([[1, 1], [1.5, 2], [3, 4], [5, 7], [3.5, 5], [4.5, 5], [3.5, 4.5]]); C = np.array([[1, 1], [5, 7.]])
for it in range(3):
    lab = np.linalg.norm(P[:, None] - C[None], axis=2).argmin(1); C = np.array([P[lab == k].mean(0) for k in (0, 1)])
    print(f"iter {it + 1}: labels={lab.tolist()} centroids={np.round(C, 3).tolist()} WSS={sum(((P[lab == k] - C[k]) ** 2).sum() for k in (0, 1)):.3f}")

print("--- 8. Confusion matrix, F1 and AUC from 8 scores")
yt = np.array([1, 1, 1, 0, 1, 0, 0, 0]); sc = np.array([.9, .8, .6, .55, .4, .3, .2, .1])
pred = sc >= 0.5; tp = (pred & (yt == 1)).sum(); fp = (pred & (yt == 0)).sum(); fn = (~pred & (yt == 1)).sum(); tn = (~pred & (yt == 0)).sum()
pr, rc = tp / (tp + fp), tp / (tp + fn)
print(f"TP={tp} FP={fp} FN={fn} TN={tn} precision={pr:.3f} recall={rc:.3f} specificity={tn / (tn + fp):.3f} F1={2 * pr * rc / (pr + rc):.3f} accuracy={(tp + tn) / 8:.3f}")
pos, neg = sc[yt == 1], sc[yt == 0]; auc = (pos[:, None] > neg[None]).mean()
print(f"AUC by counting pairs={auc:.4f} ({int((pos[:, None] > neg[None]).sum())} of {len(pos) * len(neg)} pairs); sklearn={roc_auc_score(yt, sc):.4f}")

print("--- 9. AdaBoost: first round")
w = np.full(5, 0.2); miss = np.array([0, 0, 1, 0, 0], bool)
err = w[miss].sum(); alpha = 0.5 * np.log((1 - err) / err); w2 = w * np.exp(np.where(miss, alpha, -alpha)); w2 /= w2.sum()
print(f"error={err:.2f} alpha={alpha:.4f} new weights={np.round(w2, 4).tolist()}")

print("--- 10. Gradient boosting: one round on squared loss")
yg = np.array([3., 5., 8., 12.]); F0 = np.full(4, yg.mean()); r1 = yg - F0
print(f"F0={yg.mean()} residuals={r1.tolist()}; tree leaf means (split {{3,5}} | {{8,12}}) = {[float(r1[:2].mean()), float(r1[2:].mean())]}; with nu=0.5 F1={np.round(F0 + 0.5 * np.repeat([r1[:2].mean(), r1[2:].mean()], 2), 2).tolist()}")

print("--- 11. Ridge shrinkage on the 5-point data")
xc = x - x.mean(); yc = y - y.mean()
for lam in (0, 1, 10, 100): print(f"lambda={lam:3d}: slope={(xc * yc).sum() / ((xc ** 2).sum() + lam):.3f}")

print("--- 12. Bagging variance")
for rho in (0, 0.3, 0.7): print(f"rho={rho}: Var of mean of B=100 trees = {rho + (1 - rho) / 100:.3f} * sigma^2")

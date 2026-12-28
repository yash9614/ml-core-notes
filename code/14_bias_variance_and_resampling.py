# Demonstrates: bias-variance by simulation, bootstrap CI for a metric, and target shuffling.
# Note: notes/12-metrics-and-validation.md and notes/overfitting-underfitting.md
"""Bias-variance by simulation, bootstrap CI for a model metric, and target
shuffling to see how much "signal" a flexible model finds in pure noise.

Book: ch. 2 (bootstrap), ch. 3 (multiple testing, data snooping / target
shuffling), ch. 6 (bias-variance trade-off with KNN and trees).
"""
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(0)
f = lambda x: np.sin(2 * x)
x0 = np.array([[1.0]])
print("KNN regression at x0=1: bias^2, variance, over 300 training sets")
for k in (1, 5, 25, 100):
    preds = []
    for _ in range(300):
        x = rng.uniform(0, 3, 150).reshape(-1, 1)
        y = f(x[:, 0]) + rng.normal(0, 0.3, 150)
        preds.append(KNeighborsRegressor(k).fit(x, y).predict(x0)[0])
    preds = np.array(preds)
    print(f"  k={k:3d} bias^2={(preds.mean() - f(1.0))**2:.4f} variance={preds.var():.4f}")

X, y = load_breast_cancer(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
p = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
aucs = []
for _ in range(1000):
    i = rng.integers(0, len(yte), len(yte))
    if len(np.unique(yte[i])) == 2:
        aucs.append(roc_auc_score(yte[i], p[i]))
print(f"test AUC={roc_auc_score(yte, p):.4f}, bootstrap 95% CI={np.round(np.percentile(aucs, [2.5, 97.5]), 4)}")

# Target shuffling: the training fit on shuffled labels shows how much a flexible model
# can "find" in noise; CV on shuffled labels sits at chance.
Xn = rng.normal(size=(300, 50)); yn = rng.integers(0, 2, 300)
rf = RandomForestClassifier(200, random_state=0)
print(f"pure-noise data: train accuracy={rf.fit(Xn, yn).score(Xn, yn):.2f}, "
      f"CV accuracy={cross_val_score(rf, Xn, yn, cv=5).mean():.2f}")
real = cross_val_score(rf, X, y, cv=5).mean()
shuf = [cross_val_score(rf, X, rng.permutation(y), cv=5).mean() for _ in range(5)]
print(f"breast cancer CV accuracy={real:.3f} vs shuffled-target runs {np.round(shuf, 3)} "
      f"(majority-class rate {max(y.mean(), 1 - y.mean()):.3f})")

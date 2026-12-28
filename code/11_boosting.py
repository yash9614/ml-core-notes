# Demonstrates: AdaBoost by hand, gradient boosting as residual fitting, and boosting regularisation knobs.
# Note: notes/09-ensembles.md
"""Boosting: AdaBoost written by hand, gradient boosting as fitting
residuals, learning rate / subsampling / early stopping as regularization.

Book: ch. 6 (boosting, XGBoost hyperparameters, regularization to avoid
overfitting).
"""
import numpy as np
from sklearn.datasets import make_classification, make_regression
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

# --- AdaBoost by hand (labels in {-1, +1}) ---
X, y01 = make_classification(n_samples=1500, n_features=10, random_state=0)
y = 2 * y01 - 1
Xtr, Xte, ytr, yte = train_test_split(X, y, random_state=0)
w = np.full(len(ytr), 1 / len(ytr)); F_te = np.zeros(len(yte))
for m in range(100):
    stump = DecisionTreeClassifier(max_depth=1).fit(Xtr, ytr, sample_weight=w)
    pred = stump.predict(Xtr)
    err = w[pred != ytr].sum() / w.sum()
    alpha = 0.5 * np.log((1 - err) / err)
    w *= np.exp(-alpha * ytr * pred); w /= w.sum()      # upweight the misses
    F_te += alpha * stump.predict(Xte)
    if m in (0, 9, 99):
        print(f"AdaBoost after {m+1:3d} stumps: test accuracy={(np.sign(F_te) == yte).mean():.3f}")

# --- Gradient boosting for squared loss = repeatedly fit trees to residuals ---
Xr, yr = make_regression(n_samples=800, n_features=6, noise=10, random_state=0)
Xa, Xb, ya, yb = train_test_split(Xr, yr, random_state=0)
F_a, F_b, lr = np.full(len(ya), ya.mean()), np.full(len(yb), ya.mean()), 0.1
for _ in range(200):
    t = DecisionTreeRegressor(max_depth=3).fit(Xa, ya - F_a)   # negative gradient of 1/2 (y-F)^2
    F_a += lr * t.predict(Xa); F_b += lr * t.predict(Xb)
sk = GradientBoostingRegressor(n_estimators=200, learning_rate=0.1, max_depth=3, random_state=0).fit(Xa, ya)
print(f"hand GBM test RMSE={np.sqrt(np.mean((F_b-yb)**2)):.2f}  sklearn GBM={np.sqrt(np.mean((sk.predict(Xb)-yb)**2)):.2f}")

# --- Regularization knobs: learning rate, early stopping, L2 penalty, smaller trees ---
# Scores land close together here; the point is which knobs exist. Tune them with CV.
Xc, yc = make_classification(n_samples=3000, n_features=20, n_informative=6, flip_y=0.08, random_state=1)
for params in [dict(learning_rate=1.0, max_iter=500, early_stopping=False),
               dict(learning_rate=0.1, max_iter=500, early_stopping=False),
               dict(learning_rate=0.1, max_iter=500, early_stopping=True, validation_fraction=0.15),
               dict(learning_rate=0.1, max_iter=500, early_stopping=True, l2_regularization=1.0, max_leaf_nodes=15)]:
    m = HistGradientBoostingClassifier(random_state=0, **params)
    acc = cross_val_score(m, Xc, yc, cv=5).mean()
    print(f"CV acc={acc:.3f} with", params)

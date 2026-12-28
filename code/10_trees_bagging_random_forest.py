# Demonstrates: tree impurity, depth vs CV error, bagging, random forest, OOB error and variable importance.
# Note: notes/08-decision-trees.md and notes/09-ensembles.md
"""Trees: impurity by hand, depth vs cross-validated error, bagging,
random forest, out-of-bag error, and two kinds of variable importance.

Book: ch. 6 (tree models, bagging and the random forest).
"""
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier


def gini(y):
    p = np.bincount(y) / len(y)
    return 1 - np.sum(p**2)


def entropy(y):
    p = np.bincount(y) / len(y); p = p[p > 0]
    return -np.sum(p * np.log2(p))


X, y = load_breast_cancer(return_X_y=True)
names = load_breast_cancer().feature_names
# Best single split on one feature by weighted Gini, the way a tree searches
col = list(names).index("worst radius")
xs = np.sort(np.unique(X[:, col])); best = (1, None)
for t in (xs[:-1] + xs[1:]) / 2:
    L, R = y[X[:, col] <= t], y[X[:, col] > t]
    imp = (len(L) * gini(L) + len(R) * gini(R)) / len(y)
    best = min(best, (imp, t))
print(f"root gini={gini(y):.3f} entropy={entropy(y):.3f}; best split worst radius <= {best[1]:.2f} -> weighted gini {best[0]:.3f}")
stump = DecisionTreeClassifier(max_depth=1).fit(X[:, [col]], y)
print("sklearn stump threshold:", round(stump.tree_.threshold[0], 2))

for d in (1, 2, 3, 5, 8, None):
    acc = cross_val_score(DecisionTreeClassifier(max_depth=d, random_state=0), X, y, cv=5).mean()
    print(f"tree max_depth={str(d):4s} CV accuracy={acc:.3f}")

for name, m in {
    "single tree": DecisionTreeClassifier(random_state=0),
    "bagged trees": BaggingClassifier(DecisionTreeClassifier(), n_estimators=200, random_state=0),
    "random forest": RandomForestClassifier(n_estimators=300, random_state=0),
}.items():
    print(f"{name:14s} CV accuracy={cross_val_score(m, X, y, cv=5).mean():.3f}")

rf = RandomForestClassifier(n_estimators=300, oob_score=True, random_state=0).fit(X, y)
print(f"random forest OOB accuracy={rf.oob_score_:.3f} (free validation estimate)")

Xtr, Xte, ytr, yte = train_test_split(X, y, random_state=0, stratify=y)
rf.fit(Xtr, ytr)
perm = permutation_importance(rf, Xte, yte, n_repeats=10, random_state=0)
top_imp = np.argsort(-rf.feature_importances_)[:5]
top_perm = np.argsort(-perm.importances_mean)[:5]
print("top-5 impurity importance   :", [str(names[i]) for i in top_imp])
print("top-5 permutation importance:", [str(names[i]) for i in top_perm])

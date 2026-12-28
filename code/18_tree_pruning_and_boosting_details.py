# Demonstrates: cost-complexity pruning, leaf-size limits, bagging vs boosting, and XGBoost-style search.
# Note: notes/08-decision-trees.md and notes/09-ensembles.md
"""Tree and ensemble details: cost-complexity pruning chosen by CV,
leaf-size limits, why trees cannot extrapolate, bagging vs boosting on
bias and variance, XGBoost-style hyperparameter search and early stopping.

Book: ch. 6 (tree models, bagging, random forest, boosting, XGBoost,
regularization, hyperparameters and cross-validation).
"""
import numpy as np
from sklearn.datasets import load_breast_cancer, make_friedman1
from sklearn.ensemble import BaggingRegressor, GradientBoostingRegressor, HistGradientBoostingClassifier, RandomForestRegressor
from sklearn.model_selection import RandomizedSearchCV, cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

X, y = load_breast_cancer(return_X_y=True)

# 1) Cost-complexity pruning path: alpha trades leaves for training impurity; pick alpha by CV
Xtr, Xte, ytr, yte = train_test_split(X, y, random_state=0, stratify=y)
path = DecisionTreeClassifier(random_state=0).cost_complexity_pruning_path(Xtr, ytr)
alphas = np.unique(np.round(path.ccp_alphas, 5))
scores = [(cross_val_score(DecisionTreeClassifier(ccp_alpha=a, random_state=0), Xtr, ytr, cv=5).mean(), a) for a in alphas]
best_score, best_a = max(scores)
leaves = DecisionTreeClassifier(ccp_alpha=best_a, random_state=0).fit(Xtr, ytr).get_n_leaves()
full = DecisionTreeClassifier(random_state=0).fit(Xtr, ytr)
print(f"{len(alphas)} candidate alphas; best alpha={best_a:.4f} CV acc={best_score:.3f} leaves={leaves} (full tree has {full.get_n_leaves()} leaves)")

# 2) Minimum leaf size is the other brake
for leaf in (1, 5, 20, 60):
    acc = cross_val_score(DecisionTreeClassifier(min_samples_leaf=leaf, random_state=0), X, y, cv=5).mean()
    print(f"min_samples_leaf={leaf:3d} CV acc={acc:.3f}")

# 3) Trees cannot extrapolate; a linear term can
xs = np.linspace(0, 10, 300).reshape(-1, 1); ys = 3 * xs[:, 0] + np.random.default_rng(0).normal(0, 0.5, 300)
tr = xs[:, 0] < 7
tree = DecisionTreeRegressor(max_depth=6).fit(xs[tr], ys[tr])
print(f"at x=10 truth=30; tree predicts {tree.predict([[10.0]])[0]:.1f} (flat beyond the training range)")

# 4) Bagging vs boosting: boosting cuts bias, bagging cuts variance
Xf, yf = make_friedman1(1500, noise=1.0, random_state=0)
Xa, Xb, ya, yb = train_test_split(Xf, yf, random_state=0)
rmse = lambda m: np.sqrt(np.mean((m.fit(Xa, ya).predict(Xb) - yb) ** 2))
print(f"stump           RMSE={rmse(DecisionTreeRegressor(max_depth=1)):.2f}")
print(f"deep tree       RMSE={rmse(DecisionTreeRegressor()):.2f}")
print(f"bagged deep     RMSE={rmse(BaggingRegressor(DecisionTreeRegressor(), n_estimators=200, random_state=0)):.2f}")
print(f"random forest   RMSE={rmse(RandomForestRegressor(300, random_state=0)):.2f}")
print(f"boosted stumps  RMSE={rmse(GradientBoostingRegressor(n_estimators=400, max_depth=1, learning_rate=0.1, random_state=0)):.2f}")
print(f"boosted depth-3 RMSE={rmse(GradientBoostingRegressor(n_estimators=400, max_depth=3, learning_rate=0.05, subsample=0.7, random_state=0)):.2f}")

# 5) Random search over XGBoost-style knobs + early stopping reports how many trees were really used
Xc, yc = make_friedman1(2000, noise=2.0, random_state=1); yc = (yc > np.median(yc)).astype(int)
space = dict(learning_rate=[0.03, 0.05, 0.1, 0.3], max_depth=[2, 3, 4, None], max_leaf_nodes=[8, 15, 31],
             l2_regularization=[0, 1, 10], min_samples_leaf=[5, 20, 50])
search = RandomizedSearchCV(HistGradientBoostingClassifier(max_iter=500, early_stopping=True, random_state=0),
                            space, n_iter=12, cv=5, random_state=0, n_jobs=1).fit(Xc, yc)
print("best params:", search.best_params_)
print(f"best CV accuracy={search.best_score_:.3f}; trees actually used after early stopping={search.best_estimator_.n_iter_}")
default = cross_val_score(HistGradientBoostingClassifier(random_state=0), Xc, yc, cv=5).mean()
print(f"library defaults CV accuracy={default:.3f}")

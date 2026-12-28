# Demonstrates: KNN: scaling, choosing K, distance metrics, and KNN as a feature engine.
# Note: notes/05-knn.md
"""KNN: scaling, choosing K by cross-validation, distance metrics
(Euclidean, Manhattan, Mahalanobis), and KNN as a feature engine.

Book: ch. 6 (K-nearest neighbors, distance metrics, standardization,
KNN as a feature engine).
"""
import numpy as np
from sklearn.datasets import load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, cross_val_score, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_wine(return_X_y=True)
cv = StratifiedKFold(5, shuffle=True, random_state=0)

raw = cross_val_score(KNeighborsClassifier(5), X, y, cv=cv).mean()
scaled = cross_val_score(make_pipeline(StandardScaler(), KNeighborsClassifier(5)), X, y, cv=cv).mean()
print(f"KNN k=5 accuracy raw={raw:.3f} standardized={scaled:.3f}  (proline's big scale dominates raw distances)")

for k in (1, 3, 5, 9, 15, 31, 61):
    acc = cross_val_score(make_pipeline(StandardScaler(), KNeighborsClassifier(k)), X, y, cv=cv).mean()
    print(f"k={k:3d} CV accuracy={acc:.3f}")

# Distances between two rows
a, b = X[0], X[100]
S_inv = np.linalg.inv(np.cov(X.T))
print("euclidean:", round(np.linalg.norm(a - b), 2), " manhattan:", round(np.abs(a - b).sum(), 2),
      " mahalanobis:", round(float(np.sqrt((a - b) @ S_inv @ (a - b))), 2))
for metric in ("euclidean", "manhattan"):
    m = make_pipeline(StandardScaler(), KNeighborsClassifier(9, metric=metric))
    print(f"{metric:10s} k=9 accuracy={cross_val_score(m, X, y, cv=cv).mean():.3f}")

# KNN as a feature engine: out-of-fold KNN class probabilities become new features
# for a second model (out-of-fold so the feature never sees its own label).
knn = make_pipeline(StandardScaler(), KNeighborsClassifier(15))
oof = cross_val_predict(knn, X, y, cv=cv, method="predict_proba")
Xplus = np.column_stack([X[:, :3], oof])            # deliberately weak base features + KNN feature
base = cross_val_score(make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)), X[:, :3], y, cv=cv).mean()
plus = cross_val_score(make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)), Xplus, y, cv=cv).mean()
print(f"logistic on 3 raw features={base:.3f}, + KNN-probability features={plus:.3f}")

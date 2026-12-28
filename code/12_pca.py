# Demonstrates: PCA by eigen-decomposition, SVD and sklearn, with explained variance and loadings.
# Note: notes/11-anomaly-and-pca.md
"""PCA three ways: eigen-decomposition of the covariance matrix, SVD of the
centred data, and sklearn. Explained variance, loadings, and PCA before a model.

Book: ch. 7 (principal components analysis).
"""
import numpy as np
from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_wine(return_X_y=True)
names = load_wine().feature_names
Z = StandardScaler().fit_transform(X)                  # PCA on correlations (scaled data)

C = np.cov(Z.T)
evals, evecs = np.linalg.eigh(C)
order = np.argsort(evals)[::-1]; evals, evecs = evals[order], evecs[:, order]

U, s, Vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
evals_svd = s**2 / (len(Z) - 1)

pca = PCA().fit(Z)
print("eigenvalues (cov)  :", np.round(evals[:4], 3))
print("eigenvalues (SVD)  :", np.round(evals_svd[:4], 3))
print("sklearn explained  :", np.round(pca.explained_variance_[:4], 3))
assert np.allclose(evals, pca.explained_variance_)
cum = np.cumsum(pca.explained_variance_ratio_)
print("cumulative variance ratio:", np.round(cum[:6], 3), "-> components for 80%:", int(np.argmax(cum >= 0.8) + 1))

pc1 = evecs[:, 0] * np.sign(evecs[np.argmax(abs(evecs[:, 0])), 0])
top = np.argsort(-abs(pc1))[:4]
print("largest PC1 loadings:", [(names[i], round(float(pc1[i]), 2)) for i in top])

for k in (1, 2, 3, 13):
    m = make_pipeline(StandardScaler(), PCA(k), LogisticRegression(max_iter=2000))
    print(f"logistic on first {k:2d} PCs: CV accuracy={cross_val_score(m, X, y, cv=5).mean():.3f}")

unscaled = PCA().fit(X).explained_variance_ratio_[0]
print(f"PC1 share WITHOUT scaling = {unscaled:.3f} (one large-unit column hijacks PC1)")

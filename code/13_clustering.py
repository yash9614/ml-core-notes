# Demonstrates: K-means, hierarchical linkage, Gaussian mixtures with BIC, and Gower distance for mixed data.
# Note: notes/10-clustering.md and notes/16-model-based-clustering-and-mixed-data.md
"""Clustering: K-means (elbow, silhouette), hierarchical linkage choices,
model-based clustering with Gaussian mixtures and BIC, and Gower distance
for mixed numeric/categorical data.

Book: ch. 7 (K-means, hierarchical clustering, model-based clustering,
scaling and categorical variables).
"""
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture

X, truth = make_blobs(n_samples=600, centers=4, cluster_std=[1.0, 1.5, 0.5, 2.0], random_state=7)

print("K-means: k, within-cluster SS (elbow), silhouette")
for k in range(2, 8):
    km = KMeans(k, n_init=10, random_state=0).fit(X)
    print(f"  k={k} WSS={km.inertia_:9.1f} silhouette={silhouette_score(X, km.labels_):.3f}")

print("Hierarchical clustering, cut at 4 clusters (ARI vs truth):")
for method in ("single", "complete", "average", "ward"):
    lab = fcluster(linkage(X, method=method), 4, criterion="maxclust")
    print(f"  {method:8s} ARI={adjusted_rand_score(truth, lab):.3f}")

print("Gaussian mixture: choose number of components by BIC (lower is better)")
bics = {}
for k in range(1, 8):
    for cov in ("spherical", "diag", "full"):
        bics[(k, cov)] = GaussianMixture(k, covariance_type=cov, random_state=0).fit(X).bic(X)
best = min(bics, key=bics.get)
print("  best (k, covariance) by BIC:", best)

# Gower distance: range-scaled absolute difference for numeric, 0/1 mismatch for categorical
rng = np.random.default_rng(0)
df = pd.DataFrame({"income": rng.normal(60, 20, 8).round(1),
                   "age": rng.integers(20, 70, 8),
                   "region": rng.choice(["N", "S", "E"], 8),
                   "owns_home": rng.choice(["y", "n"], 8)})
num, cat = ["income", "age"], ["region", "owns_home"]
n = len(df); D = np.zeros((n, n))
for c in num:
    v = df[c].to_numpy(float); D += np.abs(v[:, None] - v[None, :]) / (v.max() - v.min())
for c in cat:
    v = df[c].to_numpy(); D += (v[:, None] != v[None, :]).astype(float)
D /= len(num) + len(cat)
print("Gower distance matrix (first 4 rows):\n", np.round(D[:4, :4], 2))
labels = fcluster(linkage(squareform(D, checks=False), method="average"), 2, criterion="maxclust")
print("hierarchical clusters on Gower distance:", labels)

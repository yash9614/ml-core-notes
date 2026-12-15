# Model-based clustering, scaling, and mixed data

Source: *Practical Statistics for Data Scientists* ch. 7 ([chapter note](../docs/book_notes/practical_statistics_for_data_scientists/ch7-unsupervised-learning.md)). Builds on [10 clustering](10-clustering.md) and [11 PCA](11-anomaly-and-pca.md). Math: [ML_MATH §11, §16](../docs/ML_MATH.md#16-clustering-k-means-linkage-gaussian-mixtures). Code: [`code/13`](../code/13_clustering.py).

## Gaussian mixture models

- Assume the data come from $K$ multivariate normal distributions mixed in proportions $\pi_k$. Each cluster has its own mean and covariance, so clusters can be elongated, tilted or of different sizes.
- Fitted by **expectation–maximization (EM)**: compute each row's probability of belonging to each component, then re-estimate the components with those weights, and repeat.
- **Soft membership:** every row gets a probability per cluster, which is useful for borderline customers.
- **Choosing $K$ and the covariance shape by BIC:** fit a grid of models (spherical, diagonal, full covariance; $K = 1, 2, \dots$) and keep the lowest BIC. In [`code/13`](../code/13_clustering.py) BIC picks 4 spherical components, matching the 4 generated blobs.
- K-means is a special case: equal spherical covariances and hard assignments.

## Choosing a clustering method

```mermaid
flowchart TD
    Q[What does the data look like?] --> N{All numeric?}
    N -->|no, mixed types| G[Gower distance + hierarchical<br/>or k-prototypes]
    N -->|yes| S[Standardize]
    S --> B{Large n?}
    B -->|yes| K[K-means / MiniBatch K-means]
    B -->|no| H{Need a dendrogram or<br/>no K up front?}
    H -->|yes| HC[Hierarchical, try several linkages]
    H -->|no| E{Elliptical clusters or<br/>need probabilities?}
    E -->|yes| GMM[Gaussian mixture, pick K by BIC]
    E -->|no| K
    S --> D{Arbitrary shapes, noise?}
    D -->|yes| DB[DBSCAN, see note 10]
```

## Scaling and dominant variables

- Unscaled data lets the variable with the largest units decide the clusters and the first principal component. Standardize, or use a scale-free distance.
- Even with comparable units, one variable with much larger variance can dominate. Look at cluster centroids and PCA loadings to catch it.

## Categorical and mixed data

- **One-hot encoding** works for KNN, but in K-means and PCA binary columns behave oddly: they take only two values and can outweigh continuous columns.
- **Gower's distance** handles mixed data: numeric differences are divided by the column range (so each lies in $[0, 1]$), categorical columns score 0 if equal and 1 if different, and the per-column distances are averaged. Feed the distance matrix to hierarchical clustering (or PAM / k-medoids).
- **Correspondence analysis** is a PCA-like map for two categorical variables, built from their contingency table.

## Interview questions

1. GMM vs K-means? GMM allows different shapes and sizes and gives soft probabilities; K-means assumes round, similar-sized clusters and hard assignments.
2. How do you choose the number of mixture components? Fit several and pick the lowest BIC.
3. Why not one-hot encode and run K-means on mixed data? Binary columns distort Euclidean distance and the mean of a 0/1 column is not a category; use Gower plus hierarchical or k-prototypes.
4. What is a dominant variable? One whose variance is so large that it alone drives PCA or clustering.

More: [book interview bank](../interview/book_ml_questions.md#ch-7-unsupervised-learning).

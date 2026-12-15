# Ch 7 Unsupervised learning

[Index](README.md) · Previous: [Ch 6 Statistical ML](ch6-statistical-machine-learning.md)

Repo notes this extends: [10 clustering](../../../notes/10-clustering.md), [11 anomaly detection and PCA](../../../notes/11-anomaly-and-pca.md), [16 model-based clustering and mixed data](../../../notes/16-model-based-clustering-and-mixed-data.md). Scripts: [12](../../../code/12_pca.py), [13](../../../code/13_clustering.py). Math: [ML_MATH §15–§16](../../ML_MATH.md#15-pca-covariance-eigenvectors-svd).

## Big picture

Unsupervised learning finds structure without a label. In practice it serves three jobs: **summarise** many variables into a few (PCA), **group** records (clustering), and **prepare** data for supervised models (cluster labels or components as features, or a cold start when labels do not exist yet).

```mermaid
flowchart LR
    D[Numeric data] --> S[Scale variables]
    M[Mixed data] --> G[Gower distance]
    S --> PCA[PCA<br/>fewer uncorrelated axes]
    S --> KM[K-means<br/>K chosen by user]
    S --> HC[Hierarchical<br/>dendrogram, linkage]
    S --> MB[Model-based<br/>Gaussian mixtures + BIC]
    G --> HC
    C[Categorical table] --> CA[Correspondence analysis]
    PCA --> F[Features for supervised models]
    KM --> F
```

## Principal components analysis

- **Principal components** are weighted linear combinations of the numeric predictors. The weights are the **loadings**.
- Component 1 captures the most variance; each next component captures the most remaining variance while being uncorrelated with earlier ones. So a few components often carry most of the information.
- **Scree plot:** variance per component; look for the elbow to decide how many to keep.
- **Interpreting loadings:** plot the loadings of the top components. In the book's stock example, the first component is a market-wide factor (all loadings the same sign) and later components contrast sectors.
- **Scale first** when variables have different units, otherwise PCA just finds the variable with the largest variance. In [`code/12`](../../../code/12_pca.py) PC1 explains 99.8% of variance on unscaled wine data and 36% after scaling.
- **Correspondence analysis** is the analogue for categorical data: it maps the levels of two categorical variables into a low-dimensional space from their contingency table.
- Uses: dimension reduction before regression or clustering, removing redundancy among correlated predictors, and visualization.

## K-means clustering

- The user picks $K$. The algorithm alternates assigning each record to the nearest cluster mean and recomputing the means until assignments stop changing. It minimises the within-cluster sum of squares.
- It finds a local optimum, so run it from several random starts and keep the best.
- **Interpret clusters by their means** (centroids) on the original or standardized variables; profile them like customer segments.
- **Choosing K:** the elbow in within-cluster SS vs $K$ is a hint, but the book's position is that practical needs (how many segments the business can act on, stable and distinct clusters) usually decide. There is no statistically optimal $K$.

## Hierarchical clustering

- **Agglomerative:** start with every record as its own cluster and repeatedly merge the two closest clusters until one remains. The merge history is drawn as a **dendrogram**; cut it at any height to get a number of clusters, so $K$ need not be fixed up front.
- **Dissimilarity (linkage) between clusters:** complete (maximum distance between members), single (minimum; produces long chains), average, and Ward's (merge that least increases within-cluster SS). Results depend heavily on this choice. [`code/13`](../../../code/13_clustering.py) shows single linkage chaining (ARI 0.71) while complete, average and Ward recover the true groups.
- Does not scale to very large data because it needs all pairwise distances, but it is flexible with any distance, including Gower.

## Model-based clustering

- Assumes each cluster comes from its own probability distribution, usually a multivariate normal with its own mean and covariance. The whole dataset is a **mixture** of these.
- Fit several models with different numbers of components and covariance shapes, then pick the one with the best **BIC**, which rewards fit and penalises parameters.
- Gives soft (probabilistic) membership and handles elongated or differently sized clusters that K-means cannot. The cost: normality assumptions and heavier computation.

## Scaling and categorical variables

- Variables measured on different scales must be standardized so that no single variable dominates. The book's warning uses loan data: dollar amounts dwarf years employed, so unscaled PCA and K-means are driven by the large-unit columns.
- **Dominant variables:** even when units are the same, one variable with much larger variance can drive PCA or clustering. In the book's stock example, GOOGL and AMZN dominate the first two components because their price moves are largest. Check loadings and cluster profiles, and decide whether to rescale.
- **Categorical data:** convert to binary indicators (K-means then behaves oddly because binary columns have outsized influence) or use **Gower's distance**, which scales each numeric variable to 0–1 by its range and scores each categorical variable 0 (same) or 1 (different), then averages. Hierarchical clustering on a Gower distance matrix handles mixed data cleanly.
- For mixed data at scale, consider clustering on a subset of variables, or on principal components of the numeric part.

## Key takeaways

1. PCA turns correlated numeric variables into a few uncorrelated components; scale first and read the loadings.
2. K-means needs $K$ from the user and finds local optima; interpret clusters by their means.
3. Hierarchical clustering gives a dendrogram; linkage choice changes the answer.
4. Model-based clustering picks the number of clusters by BIC and gives soft memberships.
5. Scaling, dominant variables and categorical handling (Gower) often decide clustering quality.

Practice questions: [book interview bank, unsupervised section](../../../interview/book_ml_questions.md#ch-7-unsupervised-learning).

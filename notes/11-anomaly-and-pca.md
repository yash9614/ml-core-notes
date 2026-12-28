# Anomaly Detection and PCA

Source: Krish Naik materials (Isolation Forest notebook) + core concepts.  
**Industrial relevance and practical patterns added.**

## Isolation Forest – Intuition

Build random trees by picking a random feature and a random split value between the min and max of that feature in the current node. An outlier is separated in few splits, so its average path is short. The anomaly score is a normalized function of that path length.

No density estimate. Works better in higher dimensions than pure distance methods. `contamination` is your guess of the outlier rate — it only sets the decision threshold, not the trees themselves.

### Practical code

```python
from sklearn.ensemble import IsolationForest
import matplotlib.pyplot as plt
import numpy as np

# Assume df is a DataFrame of features
clf = IsolationForest(contamination=0.05, random_state=42)
predictions = clf.fit_predict(df)   # -1 = outlier, 1 = inlier

outliers = df[predictions == -1]
print(f"Detected {len(outliers)} outliers")

# Simple visualization if 2D
if df.shape[1] == 2:
    plt.scatter(df.iloc[:, 0], df.iloc[:, 1], c=predictions, cmap="coolwarm")
    plt.title("Isolation Forest Anomalies")
    plt.show()
```

## Local Outlier Factor (LOF)

Compare a point’s local density with the average local density of its neighbors.

- Reachability distance: max(k-distance of the neighbor, actual distance).
- Local reachability density: inverse of the average reachability distance.
- LOF score ≈ 1 means the point is similar to its neighbors; score ≫ 1 means it is in a sparser region.

LOF is local. Isolation Forest is global and random. Use LOF on smaller tables with clusters of different density. It gets expensive in high dimension.

## PCA – Intuition

Rotate the data onto axes that are uncorrelated and ordered by variance. Component 1 is the direction that spreads the points the most. Later components are orthogonal to the earlier ones.

**Steps**: center the columns, optionally scale, compute covariance eigenvectors (or SVD), project.

Use it to compress, to plot, or to feed a distance-based model. Do not treat components as feature importance — a component is a mixture of original columns. Dropping a low-variance component can drop a rare but predictive signal.

How many components: cumulative variance cutoff (90–95%) checked against downstream validation performance.

## Industrial relevance

- Isolation Forest and LOF are common unsupervised baselines for anomaly detection when labeled outliers are scarce (fraud, sensor faults, network intrusion).
- In production, combine unsupervised anomaly scores with business rules or a small amount of labeled data for better precision.
- `contamination` should be set based on domain knowledge or estimated outlier rate; treat it as a hyperparameter.
- PCA is widely used for dimensionality reduction before distance-based methods (KNN, clustering) and for visualization. Always scale when features have different units.
- Monitor anomaly rates over time — a sudden jump can indicate data drift or a real incident.

## From the book: Practical Statistics for Data Scientists, ch. 4 and 7

Book summaries: [ch. 4](../docs/book_notes/practical_statistics_for_data_scientists/ch4-regression-and-prediction.md), [ch. 7](../docs/book_notes/practical_statistics_for_data_scientists/ch7-unsupervised-learning.md).

- **Regression as an anomaly detector:** large standardized residuals and high Cook's distance flag unusual records ([14](14-regression-inference-and-diagnostics.md)).
- **Loadings tell the story.** In the book's stock example the first component is the market-wide factor and later components contrast sectors.
- **Scale first:** on unscaled wine data PC1 explains 99.8% of variance (one large-unit column); after scaling it is 36% ([`code/12`](../code/12_pca.py), which also computes PCA via covariance eigenvectors, SVD and sklearn).
- **Correspondence analysis** is the categorical-data counterpart of PCA.
- Math: [ML_MATH §15](../docs/ML_MATH.md#15-pca-covariance-eigenvectors-svd).
- **Round 2:** a 2×2 PCA by hand (eigenvalues 19.25 and 0.25): [worked example 6](../docs/WORKED_EXAMPLES.md#6-pca-of-a-2-by-2-covariance-matrix).

## From the reference course: anomaly score and PCA steps

Source: `1.0-Anomaly+Detection+Isolation+Forest.pdf`, `3.0-Local+Outlier+Factor+Anamoly+Detection.pdf`, `PCA.pdf` (9 pages) and `Principal+Component+Analysis+(PCA)+Implementation.ipynb`.

### Isolation Forest score

The score turns the average path length $E[h(x)]$ over the trees into a number between 0 and 1:

$$
s(x, n) = 2^{-\frac{E[h(x)]}{c(n)}}, \qquad
c(n) = 2H(n-1) - \frac{2(n-1)}{n}
$$

$c(n)$ is the average path length of an unsuccessful search in a binary search tree, and $H(i) \approx \ln i + 0.5772$ is the harmonic number. It normalises for the sample size $n$.

| average path length (n = 256, c ≈ 10.25) | score | reading |
|---|---|---|
| 3 | 0.816 | short path: anomaly |
| 6 | 0.666 | |
| 10 | 0.508 | close to the average |
| 14 | 0.388 | long path: normal |

Score near 1: anomaly. Well below 0.5: normal. Around 0.5: no clear signal. The notebook uses `IsolationForest(contamination=0.2)`; `contamination` only sets the cutoff that turns scores into −1 / 1 labels. Checked in [`code/21`](../code/21_krish_reference_worked_examples.py), section 7.

### PCA: why reduce dimensions

The PCA slides start from the **curse of dimensionality**: as the number of features grows, the data becomes sparse, distances become less meaningful, and models need far more rows. The model can overfit, and training slows down. Two remedies:

- **Feature selection:** keep a subset of the original columns (correlation, importance, VIF).
- **Feature extraction (dimensionality reduction):** build new features that combine the originals. PCA is one. Reasons the slides give: visualise the data in 2-D or 3-D, compress it, and remove redundancy.

The slides also show that two correlated features, such as "number of rooms" and "room size", can be replaced by one combined feature with little loss.

### PCA: the geometric view and the algorithm

Geometrically, PCA looks for the line (unit vector) onto which the projected points have the **maximum variance**. The projected value of a centred point $x$ on a unit vector $u$ is $u \cdot x$.

On the 2×2 example from [worked example 6](../docs/WORKED_EXAMPLES.md#6-pca-of-a-2-by-2-covariance-matrix), the variance of the projection changes with the direction:

| direction | 0° | 30° | 45° | 60° | 90° |
|---|---|---|---|---|---|
| variance of projection | 10.00 | 18.10 | 19.25 | 17.85 | 9.50 |

The maximum, 19.25, is at about 44°, the direction of the first eigenvector. Checked in [`code/21`](../code/21_krish_reference_worked_examples.py), section 9.

Algorithm steps as taught:

1. Standardise the features (the notebook does this first).
2. Compute the covariance matrix. Its diagonal holds the variances, and the off-diagonal entries the covariances.
3. Find the eigenvalues and eigenvectors of the covariance matrix (eigen-decomposition). Each eigenvector is a principal component; its eigenvalue is the variance along it.
4. Sort the eigenvectors by eigenvalue, largest first: $\mathrm{Var}(PC_1) \ge \mathrm{Var}(PC_2) \ge \dots$
5. Keep the top $k$ eigenvectors and project the data onto them.

```python
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
scaled = StandardScaler().fit_transform(df)
pca = PCA(n_components=2)
data_pca = pca.fit_transform(scaled)
print(pca.explained_variance_)
```

The notebook runs this on the breast cancer dataset (30 features) and colours the 2-D scatter by class, which shows the two classes separating along PC1.

## Diagram: PCA projection pipeline

```mermaid
flowchart LR
    A["Numeric features"] --> B["Standardise if units differ"]
    B --> C["Centre data"]
    C --> D["Covariance matrix or SVD"]
    D --> E["Eigenvectors sorted by eigenvalue"]
    E --> F["Keep top k components, e.g. 90-95% variance"]
    F --> G["Project rows onto components"]
    G --> H["Downstream model, plot or compression"]
    L["Fit PCA on training rows only"] -.-> D
```

## Interview questions

1. Explain the intuition behind Isolation Forest. Why are outliers easier to isolate?
2. What does the `contamination` parameter do? Does it change the trees?
3. When would you prefer LOF over Isolation Forest?
4. How does PCA differ from feature selection?
5. Why should you scale features before PCA?
6. How would you evaluate an unsupervised anomaly detection system in production?
7. What are the limitations of Isolation Forest on very high-dimensional or sparse data?

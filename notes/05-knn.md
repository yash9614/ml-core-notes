# K-Nearest Neighbors

Source: Krish Naik materials + core concepts.  
**Industrial relevance and practical patterns added.**

## What it is

Store the training rows. For a new point, find the k closest rows and vote (classification) or average them (regression).

No weight vector. The model is the data. Prediction cost grows with the dataset, which is why a KD-tree or ball tree exists.

## Distance and scale

Euclidean distance is dominated by the column with the largest range. **Always scale features.** A salary column will drown age if unscaled. Categorical features need a defined distance (one-hot + Euclidean is common but not perfect).

Weighted KNN: closer neighbors can vote with higher weight (inverse distance). Uniform weight treats all k neighbors equally.

## Choosing k

k = 1 memorizes the training data. Very large k predicts the global mean. Odd k avoids ties in binary classification. Pick k on a validation curve.

**Curse of dimensionality**: in high dimension every point is far from every other point. Distances stop meaning “similar.” KNN gets worse as you add junk features. Prefer PCA or feature selection before KNN.

## KD-tree and ball tree

- **KD-tree**: recursively split on one axis at a time. Fast in low dimension (roughly d ≤ 20). Degrades in high dimension.
- **Ball tree**: partitions into nested hyperspheres. Often better than KD-tree when dimension is higher.
- **Brute force**: compute every distance. Wins when n is small or d is large.

sklearn chooses automatically when `algorithm='auto'`.

### Practical code

```python
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score

pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier(n_neighbors=5, weights="distance"))
])

# Quick validation
scores = cross_val_score(pipe, X, y, cv=5, scoring="accuracy")
print("Mean accuracy:", scores.mean())

pipe.fit(X_train, y_train)
y_pred = pipe.predict(X_test)
```

## Industrial relevance

- Rarely the final production model on large tabular data (tree ensembles usually win). Useful as a baseline or when the decision boundary is highly local.
- Prediction latency grows with dataset size — problematic for real-time systems with millions of rows unless approximate nearest neighbor methods are used.
- Still common in recommendation systems (item-item or user-user collaborative filtering) and some anomaly detection setups.
- Always scale. Consider dimensionality reduction if features are high-dimensional.

## From the book: Practical Statistics for Data Scientists, ch. 6

Book summary: [ch. 6 note](../docs/book_notes/practical_statistics_for_data_scientists/ch6-statistical-machine-learning.md).

- **Mahalanobis distance** accounts for correlation between predictors through the covariance matrix; Euclidean on standardized data is its diagonal special case.
- **One-hot with all $P$ levels** is fine for KNN (no intercept, so no collinearity trap), unlike regression.
- **KNN as a feature engine:** compute out-of-fold KNN probabilities and add them as a feature to another model. In [`code/09`](../code/09_knn_and_distances.py) this lifts a weak 3-feature logistic model from 0.78 to 0.98 accuracy.
- Standardizing alone moves wine-data accuracy from 0.66 to 0.96 in the same script.
- Math: [ML_MATH §11](../docs/ML_MATH.md#11-distances-and-scaling).
- **Round 2:** a four-row example where scaling flips the nearest neighbour: [worked example 4](../docs/WORKED_EXAMPLES.md#4-knn-with-and-without-scaling).

## From the reference course: classifier and regressor notebooks

Source: `3.0-KNNClassifier.ipynb` and `3.0-KNNRegressor.ipynb`, plus `1,0-KNN+Classification+And+Regression.pdf` and `2.0-KD+Tree+Ball+Tree+.pdf`.

- **Classifier:** the prediction is the majority class among the $k$ neighbours. **Regressor:** the prediction is the mean (or distance-weighted mean) of their target values.
- The classifier notebook ends with an empty "K best" section: choosing $k$ is left as an exercise. Use a validation curve of accuracy against $k$ (see "Choosing k" above).
- Useful parameters: `n_neighbors`, `weights` (`"uniform"` or `"distance"`), `algorithm` (`"auto"`, `"ball_tree"`, `"kd_tree"`, `"brute"`), `p` (1 = Manhattan, 2 = Euclidean).
- The KD-tree splits space with axis-aligned cuts, one feature at a time. The ball tree groups points into nested balls, which handles higher dimensions better. Both only speed up the search; they do not change the prediction.
- KNN appears again as one of the candidate models in the end-to-end projects: [17 end-to-end projects](17-end-to-end-ml-projects.md).

## Diagram: KNN distance, scaling and dimensionality

```mermaid
flowchart TD
    Q["Query point"] --> SC{"Features on comparable scales?"}
    SC -- no --> FIX["Scale features using training statistics"]
    SC -- yes --> DIST["Compute distances to all training rows"]
    FIX --> DIST
    DIST --> K["Pick the k nearest rows"]
    K --> V{"Task"}
    V -- classification --> MAJ["Majority vote"]
    V -- regression --> AVG["Average of neighbour targets"]
    DIM["Many dimensions: distances become similar, neighbours less meaningful"] -.-> DIST
    KS["Small k: low bias, high variance. Large k: smoother, higher bias"] -.-> K
```

## Interview questions

1. What is trained in KNN? Almost nothing — the model is the stored data.
2. Why must you scale features before KNN?
3. How do you choose k? What happens if k is too small or too large?
4. Explain the curse of dimensionality and how it affects KNN.
5. What is the difference between KD-tree, ball tree, and brute force?
6. When would you use weighted KNN instead of uniform?
7. Why is KNN rarely used as the primary model on large production tabular datasets?
8. How does KNN handle categorical features?

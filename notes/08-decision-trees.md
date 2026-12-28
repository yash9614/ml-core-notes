# Decision Trees

Source: Krish Naik materials (diabetes regressor, practical implementations) + core concepts.  
**Industrial relevance and practical patterns added.**

## Split criteria

**Classification**
- Gini impurity: $1 - \sum p_k^2$
- Entropy: $-\sum p_k \log p_k$

**Regression**
Variance reduction (or absolute error). The leaf prediction is the mean (or median) of the targets in that leaf.

## Numeric splits

Sort the column. Candidate thresholds lie halfway between consecutive distinct values. Rows with feature ≤ threshold go left.

## Why trees overfit

A single tree can keep splitting until every leaf is pure. The top split also decides every split below it, so the tree is unstable (high variance).

## Stopping overfitting

- `max_depth`
- `min_samples_leaf` / `min_samples_split`
- Cost-complexity pruning (`ccp_alpha`)
- Ensemble methods (Random Forest, Gradient Boosting)

## Extrapolation

A tree cannot predict past the range of leaf means it saw. It produces a step function.

### Practical pattern – Decision Tree Regressor with hyperparameter tuning

```python
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.metrics import root_mean_squared_error, r2_score

# Assume X, y are prepared (e.g., diabetes dataset)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

param_grid = {
    "criterion": ["squared_error", "absolute_error"],
    "max_depth": [3, 5, 10, 15],
    "min_samples_split": [2, 5, 10],
    "max_features": ["sqrt", "log2", None]
}

grid = GridSearchCV(
    DecisionTreeRegressor(random_state=42),
    param_grid,
    cv=5,
    scoring="neg_mean_squared_error"
)
grid.fit(X_train, y_train)

print("Best params:", grid.best_params_)
best_tree = grid.best_estimator_
y_pred = best_tree.predict(X_test)
print("RMSE:", root_mean_squared_error(y_test, y_pred))
print("R²:", r2_score(y_test, y_pred))
```

### Visualization and feature importance

```python
from sklearn import tree
import matplotlib.pyplot as plt
import pandas as pd

# Visualize (keep max_depth small for readability)
plt.figure(figsize=(15, 8))
tree.plot_tree(best_tree, filled=True, max_depth=3, feature_names=X.columns)
plt.show()

# Feature importance
importances = pd.Series(best_tree.feature_importances_, index=X.columns).sort_values(ascending=False)
print(importances.head(10))
```

## Industrial relevance

- Single decision trees are highly interpretable and still used in regulated domains (credit, insurance, healthcare) where stakeholders need to see the exact rules.
- Almost never the best pure predictive model — Random Forest or gradient boosting almost always outperform them.
- Useful for feature importance exploration and for generating business rules that can be implemented without a model serving layer.
- In production, prefer shallow trees (`max_depth` 3–6) or tree ensembles; deep single trees overfit and are brittle to data shifts.
- For regression, always compare against a simple linear baseline and check residual plots.
- Tree visualization is excellent for explaining decisions to non-technical stakeholders when the tree is kept shallow.

## From the book: Practical Statistics for Data Scientists, ch. 6

Book summary: [ch. 6 note](../docs/book_notes/practical_statistics_for_data_scientists/ch6-statistical-machine-learning.md).

- **Recursive partitioning** in the book's words: at each step pick the predictor and split value that make the two child partitions most homogeneous.
- **Accuracy is a poor impurity measure.** It changes too little between candidate splits; Gini and entropy are used instead.
- **Complexity parameter (cp)** attaches a cost to each extra split; choose it with cross-validation (sklearn: `ccp_alpha`).
- [`code/10`](../code/10_trees_bagging_random_forest.py) finds the best Gini split by hand and matches sklearn's stump threshold, then shows how depth changes CV accuracy.
- Math: [ML_MATH §12](../docs/ML_MATH.md#12-decision-trees-entropy-gini-pruning).
- **Round 2:** Gini and entropy split by hand ([example 3](../docs/WORKED_EXAMPLES.md#3-choosing-a-tree-split-with-gini-and-entropy)); cost-complexity pruning path chosen by CV, leaf-size limits and the no-extrapolation demo: [`code/18`](../code/18_tree_pruning_and_boosting_details.py).

## From the reference course: information gain, numeric splits and regression trees

Source: `Decision+Tree+Classifier+.pdf`, `Decision+Tree+split+For+Numerical+Features.pdf`, `Decision+Tree+Regressor.pdf`, and the classifier and diabetes regressor notebooks.

### Entropy and information gain

$$
H(S) = -\sum_k p_k \log_2 p_k, \qquad
IG(S, A) = H(S) - \sum_v \frac{|S_v|}{|S|}\, H(S_v)
$$

The root of the tree is the feature with the largest information gain (or the largest Gini decrease). The course uses the 14-day "play tennis" table, where 9 days are "yes" and 5 are "no":

| Outlook | yes | no | entropy |
|---|---|---|---|
| root | 9 | 5 | 0.940 |
| Sunny | 2 | 3 | 0.971 |
| Overcast | 4 | 0 | 0.000 |
| Rain | 3 | 2 | 0.971 |

Weighted child entropy $= \tfrac{5}{14}(0.971) + \tfrac{4}{14}(0) + \tfrac{5}{14}(0.971) = 0.694$, so $IG(\text{Outlook}) = 0.940 - 0.694 = 0.247$. Overcast is already pure, which is why Outlook is a strong first split. Checked in [`code/21`](../code/21_krish_reference_worked_examples.py), section 2.

### Numeric features

For a numeric column the tree tries thresholds rather than categories:

1. Sort the rows by the feature.
2. Put a candidate threshold halfway between each pair of neighbouring distinct values.
3. For each threshold compute the impurity (or variance) of the two sides.
4. Keep the threshold with the best score, and compare it with the best split of every other feature.

### Regression trees: variance reduction

A regression tree predicts the mean of the targets in a leaf, and scores a split by how much it reduces the variance. For targets $40, 42, 52, 60, 56$ the root variance is $60.8$:

| split | left | right | variance reduction |
|---|---|---|---|
| ≤ 41 | 40 | 42, 52, 60, 56 | 25.0 |
| ≤ 47 | 40, 42 | 52, 60, 56 | **54.0** |
| ≤ 54 | 40, 42, 52 | 60, 56 | 42.7 |
| ≤ 58 | 40, 42, 52, 56 | 60 | 25.0 |

The best split is at 47. A sklearn stump on the same targets splits between 42 and 52, the same place. Checked in [`code/21`](../code/21_krish_reference_worked_examples.py), section 3.

### Pre-pruning grids used in the notebooks

```python
# classifier
param = {'criterion': ['gini', 'entropy', 'log_loss'],
         'splitter': ['best', 'random'],
         'max_depth': [1, 2, 3, 4, 5],
         'max_features': ['sqrt', 'log2']}
grid = GridSearchCV(DecisionTreeClassifier(), param_grid=param, cv=5, scoring='accuracy')
```

Pre-pruning sets limits before the tree grows (`max_depth`, `min_samples_split`, `min_samples_leaf`). Post-pruning grows the tree fully and then cuts branches back (`ccp_alpha`). Note: `max_features='auto'` is deprecated; use `'sqrt'` instead.

## Diagram: decision tree split and pruning

```mermaid
flowchart TD
    R["Root: all training rows"] --> S["Try candidate features and thresholds"]
    S --> B["Pick split with largest impurity drop (Gini or entropy)"]
    B --> L["Left child"]
    B --> Rt["Right child"]
    L --> ST{"Stopping rule reached? max depth, min samples"}
    Rt --> ST
    ST -- no --> S
    ST -- yes --> LF["Leaf: majority class or mean"]
    LF --> P["Optional cost-complexity pruning using validation"]
```

## Interview questions

1. How does a decision tree choose the best split?
2. Why do single decision trees overfit so easily? How do you control it?
3. Compare Gini impurity and entropy. Does the choice matter much in practice?
4. Why can’t a decision tree extrapolate beyond the training data range?
5. When would you deploy a single decision tree instead of a Random Forest?
6. Explain how `min_samples_leaf` and `max_depth` affect bias and variance.
7. Walk through building a Decision Tree pipeline with categorical encoding and evaluation.
8. What is cost-complexity pruning and when would you use it?
9. How would you tune a decision tree regressor? What metrics would you use?
10. How can you use a decision tree to explain model decisions to business stakeholders?

# Ch 6 Statistical machine learning

[Index](README.md) · Previous: [Ch 5 Classification](ch5-classification.md) · Next: [Ch 7 Unsupervised](ch7-unsupervised-learning.md)

Repo notes this extends: [05 KNN](../../../notes/05-knn.md), [08 decision trees](../../../notes/08-decision-trees.md), [09 ensembles](../../../notes/09-ensembles.md). Scripts: [09](../../../code/09_knn_and_distances.py), [10](../../../code/10_trees_bagging_random_forest.py), [11](../../../code/11_boosting.py), [14](../../../code/14_bias_variance_and_resampling.py). Math: [ML_MATH §11–§13](../../ML_MATH.md#11-distances-and-scaling).

## Big picture

These methods are **data-driven**: they impose little structure (no straight line, no distribution) and let the data define the shape. That flexibility buys accuracy and costs overfitting risk, so every method here comes with a way to control complexity, and the control is tuned with cross-validation.

```mermaid
flowchart TD
    KNN[KNN<br/>vote of K nearest rows] -->|complexity knob: K| CV[Cross-validation picks the knob]
    T[Single tree<br/>recursive partitioning] -->|depth, min leaf size, cp| CV
    T --> BAG[Bagging<br/>trees on bootstrap samples]
    BAG --> RF[Random forest<br/>+ random feature subsets per split]
    T --> BOOST[Boosting<br/>sequential trees on errors]
    BOOST --> XGB[XGBoost<br/>shrinkage, subsampling, L1/L2]
    RF -->|ntree, mtry, nodesize| CV
    XGB -->|eta, nrounds, depth, lambda, alpha| CV
```

## K-nearest neighbors

- To score a record, find the $K$ most similar training records and take a majority vote (classification) or an average (regression). Nothing is fitted in advance.
- **Distance metrics:** Euclidean by default, Manhattan as an alternative, and **Mahalanobis** when predictors are correlated (it uses the covariance matrix, which is costly to compute in high dimension).
- **One-hot encoding** of categoricals is needed. Unlike regression, KNN can use all $P$ indicators because there is no collinearity problem.
- **Standardization is essential:** otherwise the variable with the largest units dominates the distance. In [`code/09`](../../../code/09_knn_and_distances.py) accuracy goes from 0.66 to 0.96 just by standardizing.
- **Choosing K:** small $K$ overfits noise, large $K$ oversmooths. Pick it with validation data; odd values avoid ties in binary problems.
- **KNN as a feature engine:** run KNN first and feed its predicted probability (computed out-of-fold) into another model as a new feature. It adds local, neighbour-based information that a global model misses.

## Tree models

- **Recursive partitioning:** repeatedly split a partition on the predictor value that most reduces impurity in the two child partitions. Each leaf gives a class (or a mean for regression) and the path is a readable rule.
- **Impurity:** Gini impurity or entropy for classes; the book notes misclassification error is not sensitive enough for choosing splits.
- **Stopping the tree:** a fully grown tree memorises the training data. Limit it with a minimum partition or leaf size, a maximum depth, a minimum impurity reduction, or the complexity parameter (cp), and choose that limit with cross-validation.
- **Regression trees** predict the leaf mean and use squared error as impurity.
- **Why they matter:** readable rules, automatic handling of interactions and nonlinearity, no scaling needed, and they are the building block of the strongest tabular methods. A single tree is unstable and usually less accurate than an ensemble.

## Bagging and the random forest

- **Ensembles** combine many models and almost always beat any single member; this is the "wisdom of crowds" idea.
- **Bagging** (bootstrap aggregating): fit a model to each bootstrap sample and average or vote.
- **Random forest** = bagged trees + a random subset of predictors considered at each split, which decorrelates the trees and makes the average better.
- **Out-of-bag (OOB) error:** each tree skips about a third of the rows, so those rows give a free validation estimate. [`code/10`](../../../code/10_trees_bagging_random_forest.py) gets OOB 0.965 vs 5-fold CV 0.963.
- **Variable importance:** (a) the drop in accuracy when a variable's values are randomly permuted, and (b) the total impurity decrease from splits on that variable. Permutation importance is more reliable; impurity importance is free but favours high-cardinality and continuous variables.
- **Hyperparameters:** number of predictors per split (`mtry` / `max_features`), minimum leaf size (`nodesize` / `min_samples_leaf`), and maximum number of leaves (`maxnodes` / `max_leaf_nodes`). Number of trees mostly affects stability, not overfitting.

## Boosting

- **Idea:** fit models in sequence, each one concentrating on the records the previous models got wrong. **AdaBoost** reweights misclassified rows; **gradient boosting** fits each new tree to the residuals (the gradient of the loss); **stochastic gradient boosting** also samples rows (and columns) at each step and generally performs best.
- **XGBoost** is the book's reference implementation: fast, regularized and available in every language.
- **Boosting overfits if left alone.** The controls:
  - `eta` (learning rate, shrinkage): smaller steps, more rounds, better generalization.
  - `nrounds`: the number of trees, chosen by cross-validation or early stopping.
  - `max_depth`: tree size. Shallow trees (depth 2–6) are typical.
  - `subsample` and `colsample_bytree`: random rows and columns per tree.
  - `lambda` (L2) and `alpha` (L1): penalties on leaf weights, the same idea as ridge and lasso in ch. 4.
- **Hyperparameter search** uses cross-validation over a grid (or random search). The book's example shows that a heavily regularized model can beat the default even though its training error is worse.
- [`code/11`](../../../code/11_boosting.py) writes AdaBoost and squared-loss gradient boosting by hand and matches sklearn.

## Key takeaways

1. KNN and trees fit structure from the data; complexity control (K, depth, leaf size) is the main hyperparameter.
2. Standardize for KNN; do not bother for trees.
3. A random forest is bagging plus feature subsampling, with free OOB validation and variable importance.
4. Boosting fits errors sequentially; shrinkage, subsampling, depth limits and L1/L2 penalties keep it from overfitting.
5. Every knob is chosen by cross-validation, never on the test set.

Practice questions: [book interview bank, statistical ML section](../../../interview/book_ml_questions.md#ch-6-statistical-machine-learning).

# Must-know ML concepts

Sixty concepts that come up again and again in practice and interviews, each in one or two sentences with the place to learn more. Ordered the way you meet them in a project. Source: the ML curriculum of *Practical Statistics for Data Scientists* plus this repo's algorithm notes.

```mermaid
mindmap
  root((ML must-knows))
    Data
      Types and encoding
      Robust statistics
      Skew and transforms
      Outliers
      Missing values
    Validation
      Holdout and CV
      Leakage
      Bootstrap
      Bias variance
      Data snooping
    Regression
      Least squares
      Inference
      Diagnostics
      Regularization
      Splines
    Classification
      Logistic and GLM
      Naive Bayes and LDA
      Metrics
      Imbalance
      Cutoffs and calibration
    Models
      KNN
      Trees
      Bagging
      Boosting
      SVM
    Unsupervised
      PCA
      K-means
      Hierarchical
      Mixtures
      Scaling and Gower
```

## A. Data and exploration

| # | Concept | In one line | Learn more |
|---|---|---|---|
| 1 | Feature types | Numeric, nominal and ordinal columns need different encodings; the meaning decides, not the storage type. | [01 EDA](book_notes/practical_statistics_for_data_scientists/01-eda-for-features.md) |
| 2 | Robust location and spread | Median, trimmed mean, MAD and IQR survive outliers; mean and SD do not. | [01 EDA](book_notes/practical_statistics_for_data_scientists/01-eda-for-features.md) |
| 3 | Skew and transforms | Right-skewed positives usually need a log before linear or distance models. | [`code/15`](../code/15_eda_for_features.py) |
| 4 | Outlier triage | Decide error, rare-real or target before deleting; the rule depends on the scale. | [01 EDA](book_notes/practical_statistics_for_data_scientists/01-eda-for-features.md) |
| 5 | Correlation limits | Pearson is linear and outlier-sensitive; use ranks or plots; it is not causation. | [`code/15`](../code/15_eda_for_features.py) |
| 6 | QQ-plot | Straight line means roughly normal; curved tails mean heavy tails or skew. | [01 EDA](book_notes/practical_statistics_for_data_scientists/01-eda-for-features.md) |
| 7 | Missing data | Impute inside the pipeline, add a missing indicator, never impute with the target. | [practical workflow](../notes/practical-workflow.md) |
| 8 | Scaling | Standardize for KNN, K-means, PCA, SVM and penalised models; trees do not care. | [ML_MATH `11](ML_MATH.md#11-distances-and-scaling) |

## B. Validation and uncertainty

| # | Concept | In one line | Learn more |
|---|---|---|---|
| 9 | Train / validation / test | Tune on validation, report once on test. | [12](../notes/12-metrics-and-validation.md) |
| 10 | Cross-validation | Rotate the held-out fold; stratify for rare classes; group or time-split when rows depend on each other. | [ML_MATH `19](ML_MATH.md#19-resampling-bootstrap-and-cross-validation) |
| 11 | Data leakage | Any information at training time that will not exist at prediction time; the cure is the Pipeline. | [`code/16`](../code/16_sampling_leakage_experiments.py) |
| 12 | Bias–variance | Error = bias² + variance + noise; complexity moves bias and variance in opposite directions. | [ML_MATH `18](ML_MATH.md#18-biasvariance-decomposition) |
| 13 | Overfitting signals | Train error far below validation error; scores that fall as complexity rises. | [overfitting](../notes/overfitting-underfitting.md) |
| 14 | Data snooping | Many tries find chance patterns; hold out fresh data and use target shuffling. | [`code/14`](../code/14_bias_variance_and_resampling.py) |
| 15 | Bootstrap | Resample with replacement for SEs and intervals on any statistic. | [02 sampling](book_notes/practical_statistics_for_data_scientists/02-sampling-leakage-and-experiments.md) |
| 16 | Standard error | $\sigma/\sqrt{n}$ for a mean; halving the error needs four times the data. | [02 sampling](book_notes/practical_statistics_for_data_scientists/02-sampling-leakage-and-experiments.md) |
| 17 | Confidence vs prediction interval | The prediction interval adds the noise of a single new value. | [WORKED `1](WORKED_EXAMPLES.md#1-least-squares-r-squared-standard-errors-intervals-leverage) |
| 18 | Selection bias | The sample must represent where the model will run; more rows do not fix bias. | [02 sampling](book_notes/practical_statistics_for_data_scientists/02-sampling-leakage-and-experiments.md) |
| 19 | A/B testing and p-values | Random assignment gives causal estimates; a p-value is not the probability the null is true. | [WORKED `15](WORKED_EXAMPLES.md#15-ab-test-z-test-and-sample-size) |
| 20 | Multiple testing | $m$ tests at $\alpha$ yield about $m\alpha$ false positives; adjust or validate. | [`code/16`](../code/16_sampling_leakage_experiments.py) |
| 21 | Power and sample size | Smaller effects need quadratically more data; plan $n$ first. | [WORKED `15](WORKED_EXAMPLES.md#15-ab-test-z-test-and-sample-size) |

## C. Regression

| # | Concept | In one line | Learn more |
|---|---|---|---|
| 22 | Least squares | Minimise squared residuals; closed form $(X^\top X)^{-1}X^\top y$; geometric projection. | [ML_MATH `2](ML_MATH.md#2-least-squares-and-the-normal-equation) |
| 23 | RMSE vs RSE vs $R^2$ | RSE adjusts for degrees of freedom; $R^2$ is variance explained and always rises with features. | [WORKED `1](WORKED_EXAMPLES.md#1-least-squares-r-squared-standard-errors-intervals-leverage) |
| 24 | Coefficient meaning | Effect of one predictor with the others held fixed. | [14](../notes/14-regression-inference-and-diagnostics.md) |
| 25 | Dummy encoding | $P-1$ columns plus an intercept, or the matrix is singular. | [`code/17`](../code/17_weighted_robust_factor_regression.py) |
| 26 | Multicollinearity and VIF | Correlated predictors inflate coefficient variance but not necessarily prediction error. | [`code/02`](../code/02_regression_diagnostics.py) |
| 27 | Confounding | An omitted common cause creates spurious coefficients. | [`code/02`](../code/02_regression_diagnostics.py) |
| 28 | Interactions | When one variable's effect depends on another, add the product term. | [`code/17`](../code/17_weighted_robust_factor_regression.py) |
| 29 | Leverage, influence, Cook's distance | Unusual X × large residual = influential row. | [ML_MATH `4](ML_MATH.md#4-regression-diagnostics-leverage-influence-vif) |
| 30 | Heteroskedasticity | Unbiased coefficients, wrong standard errors; use robust SEs or weights. | [`code/17`](../code/17_weighted_robust_factor_regression.py) |
| 31 | Weighted and robust regression | Weights express row importance; Huber loss tames outliers. | [`code/17`](../code/17_weighted_robust_factor_regression.py) |
| 32 | Splines and GAMs | Flexible smooth terms that avoid polynomial edge blow-ups. | [`code/04`](../code/04_nonlinear_regression.py) |
| 33 | Regularization (L1/L2) | Shrink weights; L1 selects, L2 stabilises. | [ML_MATH `9](ML_MATH.md#9-regularization-l2-l1-elastic-net) |
| 34 | AIC / BIC and stepwise | Penalised fit criteria; stepwise searches subsets but overfits to the search. | [`code/03`](../code/03_model_selection_cv.py) |
| 35 | Extrapolation | Never trust predictions outside the training range. | [`code/04`](../code/04_nonlinear_regression.py) |

## D. Classification

| # | Concept | In one line | Learn more |
|---|---|---|---|
| 36 | Score vs cutoff | Models output propensities; the cutoff comes from costs. | [WORKED `14](WORKED_EXAMPLES.md#14-cost-based-cutoff) |
| 37 | Logit, odds, odds ratio | Linear in log-odds; $e^{\beta}$ multiplies the odds. | [WORKED `2](WORKED_EXAMPLES.md#2-logistic-regression-probability-log-loss-one-gradient-step) |
| 38 | GLM | Family plus link; logistic = binomial + logit; Poisson = counts + log. | [`code/06`](../code/06_logistic_regression_glm.py) |
| 39 | Log loss and deviance | The likelihood-based loss for probabilities. | [ML_MATH `8](ML_MATH.md#8-logistic-regression-sigmoid-odds-log-loss) |
| 40 | Naive Bayes | Multiply per-feature likelihoods; good ranking, poor probabilities. | [WORKED `5](WORKED_EXAMPLES.md#5-naive-bayes-with-laplace-smoothing) |
| 41 | LDA / QDA | Gaussian classes with shared or separate covariances; supervised projection. | [15](../notes/15-discriminant-analysis.md) |
| 42 | Confusion matrix metrics | Recall, specificity, precision, accuracy, $F_1$; know which error costs more. | [WORKED `8](WORKED_EXAMPLES.md#8-confusion-matrix-f1-and-auc) |
| 43 | ROC and AUC | AUC = probability a random positive outranks a random negative. | [`code/07`](../code/07_classification_metrics.py) |
| 44 | PR curve | The honest curve for rare positives. | [`code/19`](../code/19_calibration_rare_class_and_uplift.py) |
| 45 | Lift and gains | Targeting value of the top-scored slice. | [`code/07`](../code/07_classification_metrics.py) |
| 46 | Rare-class strategies | Under-/oversample, weights, SMOTE, cost-based cutoff; always evaluate on the true distribution. | [`code/08`](../code/08_imbalanced_data.py) |
| 47 | Calibration and prior shift | Rebalanced training inflates probabilities; correct on the odds scale. | [WORKED `13](WORKED_EXAMPLES.md#13-correcting-probabilities-after-undersampling) |
| 48 | Uplift | Model the treatment effect, not the response. | [`code/19`](../code/19_calibration_rare_class_and_uplift.py) |

## E. Models for tabular data

| # | Concept | In one line | Learn more |
|---|---|---|---|
| 49 | KNN | Vote of nearest rows; scale features; tune $K$. | [05](../notes/05-knn.md) |
| 50 | Distance choices | Euclidean, Manhattan, Mahalanobis, cosine, Gower fit different data. | [ML_MATH `11](ML_MATH.md#11-distances-and-scaling) |
| 51 | Impurity and splits | Gini and entropy pick splits; the best split is the largest impurity drop. | [WORKED `3](WORKED_EXAMPLES.md#3-choosing-a-tree-split-with-gini-and-entropy) |
| 52 | Tree pruning | Cost-complexity $\alpha$ and leaf-size limits chosen by CV. | [`code/18`](../code/18_tree_pruning_and_boosting_details.py) |
| 53 | Bagging and random forest | Average decorrelated trees; OOB error is free validation. | [WORKED `12](WORKED_EXAMPLES.md#12-variance-of-a-bagged-ensemble) |
| 54 | Boosting and XGBoost | Sequential fits to residuals; shrinkage, depth, subsampling, L1/L2 and early stopping control it. | [WORKED `10](WORKED_EXAMPLES.md#10-gradient-boosting-one-round-on-squared-loss) |
| 55 | Variable importance | Impurity importance is free but biased; permutation importance is better. | [`code/10`](../code/10_trees_bagging_random_forest.py) |
| 56 | SVM margin and kernels | Maximise the margin; kernels give nonlinear boundaries. | [07](../notes/07-svm.md) |

## F. Unsupervised learning

| # | Concept | In one line | Learn more |
|---|---|---|---|
| 57 | PCA | Orthogonal directions of maximum variance; scale first; read loadings. | [WORKED `6](WORKED_EXAMPLES.md#6-pca-of-a-2-by-2-covariance-matrix) |
| 58 | K-means | Alternate assign and update; local optima; $K$ is a practical choice. | [WORKED `7](WORKED_EXAMPLES.md#7-k-means-by-hand) |
| 59 | Hierarchical clustering and linkage | Dendrogram; single chains, complete and Ward are compact. | [`code/13`](../code/13_clustering.py) |
| 60 | Mixtures, BIC and Gower | Soft clusters chosen by BIC; Gower distance for mixed data. | [16](../notes/16-model-based-clustering-and-mixed-data.md) |

## How to use this page

1. Cover the right-hand columns and explain each concept aloud.
2. Anything you stumble on, follow the link and run the script.
3. Pair with the [flashcards](../interview/book_ml_questions_round2.md#flashcards) for retrieval practice.

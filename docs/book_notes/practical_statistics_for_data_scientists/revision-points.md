# Revision points by section (book "Key Ideas" boxes, rewritten)

[Index](README.md)

The book closes every section with a short list of key ideas. Below they are condensed into revision points, with a pointer to the repo file that teaches each one. Use this the night before an interview; use the chapter notes to learn.

## Chapter 1: Exploratory data analysis

| Section | Revise this | Where |
|---|---|---|
| Data types | Know numeric vs categorical vs ordinal; type decides the encoding and the model. | [01](01-eda-for-features.md) |
| Rectangular data | A data frame is records × features plus an outcome. Everything else is converted to this. | [01](01-eda-for-features.md) |
| Location | Median and trimmed mean resist outliers; the mean does not. Weighted versions handle unequal rows. | [01](01-eda-for-features.md) |
| Variability | Variance and SD are outlier-sensitive; MAD and IQR are robust; use $n-1$. | [01](01-eda-for-features.md) |
| Distribution | Percentiles, boxplots, histograms, density plots each show a different aspect. | [01](01-eda-for-features.md) |
| Categorical data | Mode, proportions, bar charts; the expected value of a category needs numeric levels. | [01](01-eda-for-features.md) |
| Correlation | Coefficient in $[-1, 1]$, linear only, outlier-sensitive; matrix for screening. | [01](01-eda-for-features.md) |
| Two or more variables | Hexbin or contours for dense scatter, contingency tables for categories, boxplots for mixed. | [01](01-eda-for-features.md) |

## Chapter 2: Data and sampling distributions

| Section | Revise this | Where |
|---|---|---|
| Random sampling | Quality beats quantity: a biased big sample stays biased. Stratify to guarantee rare groups. | [02](02-sampling-leakage-and-experiments.md) |
| Selection bias | Looking at many options or selecting on outcome inflates results; keep a holdout. | [02](02-sampling-leakage-and-experiments.md) |
| Sampling distribution | A statistic varies by sample; its SD is the standard error; the CLT makes means near-normal. | [02](02-sampling-leakage-and-experiments.md) |
| Bootstrap | Resample with replacement to get SEs and intervals with no formulas. | [02](02-sampling-leakage-and-experiments.md) |
| Confidence intervals | A range built to cover the truth in a stated share of repeated samples. | [02](02-sampling-leakage-and-experiments.md) |
| Normal, QQ-plot | QQ-plot judges normality visually; standardizing gives z-scores. | [01](01-eda-for-features.md) |
| Long tails | Extremes are more common than the normal predicts; do not assume normal blindly. | [01](01-eda-for-features.md) |
| Student's t | Heavier tails; used for small-sample intervals and regression t-statistics. | [01](01-eda-for-features.md) |
| Binomial, Poisson, exponential, Weibull | Binary counts, event counts, time between events, time to failure. | [01](01-eda-for-features.md) |

## Chapter 3: Statistical experiments and significance testing

| Section | Revise this | Where |
|---|---|---|
| A/B testing | Random assignment, one pre-chosen metric, control group. | [02](02-sampling-leakage-and-experiments.md) |
| Hypothesis tests | They guard against being fooled by chance, not by bias or a bad design. | [02](02-sampling-leakage-and-experiments.md) |
| Resampling | Permutation tests need no distribution assumptions. | [02](02-sampling-leakage-and-experiments.md) |
| p-values | Probability of a result this extreme under the null; not the probability the null is true. | [02](02-sampling-leakage-and-experiments.md) |
| t-tests | Compare two means with the t-distribution. | [02](02-sampling-leakage-and-experiments.md) |
| Multiple testing | More tests, more false positives; adjust or validate. | [02](02-sampling-leakage-and-experiments.md) |
| Degrees of freedom | Free values after estimating parameters; the $n-1$ and $n-p-1$ in denominators. | [02](02-sampling-leakage-and-experiments.md) |
| ANOVA | Compare many groups with the F-statistic: between-group vs within-group variance. | [02](02-sampling-leakage-and-experiments.md) |
| Chi-square | Observed vs expected counts for categories. | [02](02-sampling-leakage-and-experiments.md) |
| Multi-arm bandits | Adaptive allocation to the best option while testing. | [02](02-sampling-leakage-and-experiments.md) |
| Power and sample size | Effect size, $\alpha$, power and $n$ are tied; plan $n$ before the test. | [02](02-sampling-leakage-and-experiments.md) |

## Chapter 4: Regression and prediction

| Section | Revise this | Where |
|---|---|---|
| Simple linear regression | Line fitted by least squares; gives fitted values and residuals; used to explain and to predict. | [ch 4](ch4-regression-and-prediction.md) |
| Multiple regression | Judge by RMSE and $R^2$; coefficient SEs show reliability; stepwise automates selection; weights emphasise rows. | [ch 4](ch4-regression-and-prediction.md), [WORKED `1](../../WORKED_EXAMPLES.md) |
| Prediction | Extrapolation is dangerous; CIs cover the mean, PIs cover individuals; the bootstrap gives either. | [ch 4](ch4-regression-and-prediction.md) |
| Factor variables | $P-1$ dummies; merge sparse levels; ordered levels can be numeric. | [14](../../../notes/14-regression-inference-and-diagnostics.md) |
| Interpreting coefficients | Correlated predictors → unstable coefficients; confounders → spurious effects; interactions → conditional effects. | [14](../../../notes/14-regression-inference-and-diagnostics.md) |
| Diagnostics | Outliers show data problems; single records matter on small data; heteroskedasticity and non-normality matter for inference only. | [14](../../../notes/14-regression-inference-and-diagnostics.md) |
| Nonlinear regression | Polynomials, splines with knots, GAMs. | [ch 4](ch4-regression-and-prediction.md), [`code/04`](../../../code/04_nonlinear_regression.py) |

## Chapter 5: Classification

| Section | Revise this | Where |
|---|---|---|
| Naive Bayes | Works with categorical predictors; inverts "predictors given outcome" into "outcome given predictors". | [06](../../../notes/06-naive-bayes.md) |
| Discriminant analysis | Uses the covariance matrix to build a linear score per class. | [15](../../../notes/15-discriminant-analysis.md) |
| Logistic regression | Linear model for the log-odds; fitted iteratively; fast to score. | [04](../../../notes/04-logistic-regression.md) |
| Evaluation | Accuracy is a first step; use recall, specificity, precision, AUC and lift. | [12](../../../notes/12-metrics-and-validation.md) |
| Imbalanced data | Under-/oversample, weight, generate (SMOTE), or change the cutoff; the rare class is usually the valuable one. | [class imbalance](../../../notes/class-imbalance.md) |

## Chapter 6: Statistical machine learning

| Section | Revise this | Where |
|---|---|---|
| KNN | Vote of the $K$ most similar rows; standardize; tune $K$ on validation data; useful as a first-stage feature engine. | [05](../../../notes/05-knn.md) |
| Trees | Successive splits that minimize impurity; fully grown trees overfit; readable rules. | [08](../../../notes/08-decision-trees.md) |
| Bagging and random forest | Average bootstrapped models; add random predictor subsets; get variable importance. | [09](../../../notes/09-ensembles.md) |
| Boosting | Sequential models focused on errors; stochastic gradient boosting is strongest; XGBoost is the standard tool; regularize to avoid overfitting. | [09](../../../notes/09-ensembles.md) |

## Chapter 7: Unsupervised learning

| Section | Revise this | Where |
|---|---|---|
| PCA | Linear combinations with minimal correlation; a few explain most variance; numeric data only. | [11](../../../notes/11-anomaly-and-pca.md) |
| K-means | User picks $K$; assign to nearest mean, recompute, repeat; practical needs choose $K$. | [10](../../../notes/10-clustering.md) |
| Hierarchical | Agglomerate from singletons; dendrogram shows all $K$; linkage choice matters. | [10](../../../notes/10-clustering.md) |
| Model-based | Mixtures of distributions; pick the model and $K$ by BIC. | [16](../../../notes/16-model-based-clustering-and-mixed-data.md) |
| Scaling | Standardize so scale does not decide results; Gower's distance for mixed data. | [16](../../../notes/16-model-based-clustering-and-mixed-data.md) |

## Details the first pass skimmed

- **Trimmed mean** is the book's preferred robust mean: drop a fixed share from each tail. Weighted median is its counterpart for unequal weights.
- **Degrees of freedom and $n-p-1$:** every estimated coefficient uses one degree of freedom, which is why RSE divides by $n-p-1$.
- **Dummy coding choices:** reference (compare to a baseline), one-hot (all levels, for non-linear models), deviation (compare to the grand mean).
- **Confounding vs correlated predictors:** the first is an omitted variable; the second is included variables overlapping. Different problems, different fixes.
- **Partial residual plots** isolate one predictor's relationship; a curve is the signal to add a spline or polynomial term.
- **Type of impurity:** Gini and entropy are close; misclassification error is too coarse for choosing splits.
- **Out-of-bag samples** are about a third of the rows per tree, giving a validation estimate for free.
- **Boosting hyperparameters** are tuned by cross-validation; the book's example shows a heavily regularized model with worse training error beating the default on held-out data.
- **Correspondence analysis** is the categorical counterpart of PCA; it is mainly a visualization tool.
- **Dominant variables** can drive PCA and clustering even after units are aligned; read the loadings.

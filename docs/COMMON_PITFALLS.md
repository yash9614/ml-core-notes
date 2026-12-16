# Common pitfalls and mistakes

Mistakes the book warns about (directly or by example), plus the ones that follow from its logic. Each has a symptom, a cause and a fix, and a pointer to something runnable or to read.

## Data and validation

| Pitfall | Symptom | Fix | See |
|---|---|---|---|
| Fitting scaler, imputer or feature selector on all rows | CV score high, production score low | Put every step in a Pipeline; fit on training folds only | [`code/16`](../code/16_sampling_leakage_experiments.py) |
| Random split on dependent rows (same customer, same session) | Validation much better than reality | GroupKFold; split by entity | [`code/16`](../code/16_sampling_leakage_experiments.py) |
| Random split on time series | Great backtest, bad forecast | Split by time, validate forward | [12](../notes/12-metrics-and-validation.md) |
| Tuning on the test set | Test score "too good" | Hold out a set used once; nested CV | [ML_MATH `19](ML_MATH.md#19-resampling-bootstrap-and-cross-validation) |
| Trusting a big but biased sample | Confident, wrong | Check how rows were selected | [02](book_notes/practical_statistics_for_data_scientists/02-sampling-leakage-and-experiments.md) |
| Trying many models and reporting the best | Optimistic result | Count what you tried; use a fresh holdout; target shuffling | [`code/14`](../code/14_bias_variance_and_resampling.py) |
| Test set too small to rank models | Differences within noise | Bootstrap the metric; report an interval | [`code/14`](../code/14_bias_variance_and_resampling.py) |

## Regression

| Pitfall | Symptom | Fix | See |
|---|---|---|---|
| Extrapolating | Absurd predictions outside the data range | Restrict use, or use a model with known behaviour there | [`code/04`](../code/04_nonlinear_regression.py) |
| Using $R^2$ to compare models with different numbers of features | $R^2$ always rises | Adjusted $R^2$, AIC, CV RMSE | [14](../notes/14-regression-inference-and-diagnostics.md) |
| All $P$ dummies plus an intercept | Singular matrix, NaN coefficients | $P-1$ dummies | [`code/17`](../code/17_weighted_robust_factor_regression.py) |
| Reading coefficients as causal | Wrong business conclusion | Look for confounders; use experiments | [`code/02`](../code/02_regression_diagnostics.py) |
| Dropping a variable because its p-value is large when it is correlated with another | Unstable model | Check VIF; test the pair jointly | [`code/02`](../code/02_regression_diagnostics.py) |
| Believing p-values after stepwise selection | Too many "significant" variables | Validate on new data | [`code/03`](../code/03_model_selection_cv.py) |
| Ignoring heteroskedasticity for intervals | Intervals too narrow or wide in places | Robust SEs, transform, WLS | [`code/17`](../code/17_weighted_robust_factor_regression.py) |
| Deleting influential points without looking | Hides real behaviour | Investigate: error, anomaly or genuine? | [`code/02`](../code/02_regression_diagnostics.py) |
| High-degree polynomials | Wild edges | Splines or GAMs | [`code/04`](../code/04_nonlinear_regression.py) |

## Classification and imbalance

| Pitfall | Symptom | Fix | See |
|---|---|---|---|
| Reporting accuracy on a rare class | 99% accuracy, no value | Recall, precision, PR-AUC, lift, cost | [`code/07`](../code/07_classification_metrics.py) |
| Using 0.5 as the cutoff by default | Missed cases or alarm floods | Choose from costs on validation data | [`code/19`](../code/19_calibration_rare_class_and_uplift.py) |
| Using rebalanced-model probabilities as probabilities | Overstated risk | Prior-correct or calibrate | [WORKED `13](WORKED_EXAMPLES.md#13-correcting-probabilities-after-undersampling) |
| Resampling before the split | Duplicates in validation; inflated score | Resample inside training folds only | [class imbalance](../notes/class-imbalance.md) |
| Trusting naive Bayes probabilities | Overconfident scores | Use for ranking, or calibrate | [`code/05`](../code/05_naive_bayes_and_lda.py) |
| Using ROC-AUC alone on rare positives | Looks excellent, precision is poor | Add PR-AUC | [`code/19`](../code/19_calibration_rare_class_and_uplift.py) |
| Confusing lift with uplift | Targeting people who would have bought anyway | Model treatment effect with a randomized test | [`code/19`](../code/19_calibration_rare_class_and_uplift.py) |

## Trees, ensembles and KNN

| Pitfall | Symptom | Fix | See |
|---|---|---|---|
| Unpruned single tree | Perfect train, poor test | Limit depth or leaf size, or prune with CV | [`code/18`](../code/18_tree_pruning_and_boosting_details.py) |
| Not scaling for KNN | One column decides everything | Standardize | [WORKED `4](WORKED_EXAMPLES.md#4-knn-with-and-without-scaling) |
| Choosing $K$ on training accuracy | $K = 1$ looks perfect | Validation curve | [`code/09`](../code/09_knn_and_distances.py) |
| Impurity importance for high-cardinality features | ID-like columns on top | Permutation importance | [`code/10`](../code/10_trees_bagging_random_forest.py) |
| Expecting trees to extrapolate | Flat predictions beyond the data | Linear component or transform the target | [`code/18`](../code/18_tree_pruning_and_boosting_details.py) |
| Boosting with a big learning rate and no stopping | Validation error rises | Smaller $\nu$, early stopping, subsample, penalties | [`code/11`](../code/11_boosting.py) |
| Believing more trees overfit a random forest | Under-sized forests | More trees only stabilise; tune depth and features | [09](../notes/09-ensembles.md) |

## Unsupervised learning

| Pitfall | Symptom | Fix | See |
|---|---|---|---|
| PCA or K-means on unscaled data | One variable dominates | Standardize first | [`code/12`](../code/12_pca.py) |
| Choosing $K$ only by the elbow | Ambiguous curve | Silhouette, stability, and what the business can use | [`code/13`](../code/13_clustering.py) |
| Single linkage on noisy data | Long chains | Average, complete or Ward | [`code/13`](../code/13_clustering.py) |
| One-hot columns inside K-means | Binary columns distort distance | Gower distance plus hierarchical, or k-prototypes | [16](../notes/16-model-based-clustering-and-mixed-data.md) |
| Reading PCA signs as meaningful | Contradictory loadings between runs | Signs are arbitrary; interpret magnitudes and relative signs | [ML_MATH `15](ML_MATH.md#15-pca-covariance-eigenvectors-svd) |
| Treating clusters as ground truth | Segments with no action | Profile, check stability, test on a decision | [10](../notes/10-clustering.md) |

## EDA and statistics

| Pitfall | Symptom | Fix | See |
|---|---|---|---|
| Using the mean on skewed data | Typical value misleading | Median, trimmed mean, log scale | [`code/15`](../code/15_eda_for_features.py) |
| Pearson correlation on curved data | Reports 0 for a strong relation | Plot it; use rank or nonlinear measures | [`code/15`](../code/15_eda_for_features.py) |
| Reading a p-value as the chance the null is true | Overstated certainty | Report effect size and an interval | [02](book_notes/practical_statistics_for_data_scientists/02-sampling-leakage-and-experiments.md) |
| Testing many hypotheses without adjusting | False discoveries | Bonferroni or FDR; validate | [`code/16`](../code/16_sampling_leakage_experiments.py) |
| Peeking at an A/B test and stopping when significant | Inflated false positives | Fix the sample size in advance, or use a sequential method | [02](book_notes/practical_statistics_for_data_scientists/02-sampling-leakage-and-experiments.md) |

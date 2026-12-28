# Interview gotchas: high-frequency ML traps

Short, concrete traps that interviewers use to test whether you have actually trained and evaluated models. Each one gives the failure mode, how it shows up, and the fix. For symptom → cause → fix across the whole workflow see [common pitfalls](docs/COMMON_PITFALLS.md); for debugging scenarios see [Spot the Bug S1–S12](interview/codebasics_interview_qa_answers.md#spot-the-bug--debugging-scenarios) and [S13–S20](interview/case_study_interview_qa.md#spot-the-bug--continued).

## Contents

- [1. Data leakage](#1-data-leakage)
- [2. Improper validation](#2-improper-validation)
- [3. Class imbalance pitfalls](#3-class-imbalance-pitfalls)
- [4. Misreading feature importance, p-values and coefficients](#4-misreading-feature-importance-p-values-and-coefficients)
- [5. Overfitting vs underfitting signals](#5-overfitting-vs-underfitting-signals)
- [6. Calibration and threshold traps](#6-calibration-and-threshold-traps)
- [Quick self-check](#quick-self-check)

## 1. Data leakage

Leakage means the model sees information at training time that it would not have when predicting, or the evaluation data influences fitting. The score looks excellent and production disappoints.

### Target leakage

- **Failure mode:** a feature is a consequence of the target or is recorded after it. Examples: `account_closed_date` when predicting churn, `treatment_outcome_code` when predicting diagnosis, a "refund issued" flag when predicting fraud.
- **How it shows up:** one feature dominates importance, and validation AUC is suspiciously close to 1.
- **Fix:** for every feature ask "would this value be known at the moment of prediction?" Drop features created after the outcome, and rebuild features with a point-in-time rule.

### Train–test contamination

- **Failure mode:** scaling, imputation, encoding, outlier removal, PCA or feature selection is fitted on the full dataset before splitting. Test-set statistics leak into training.
- **How it shows up:** validation scores are slightly optimistic, and the gap appears in production.
- **Fix:** split first; fit preprocessing on training folds only, ideally inside a `Pipeline` + `ColumnTransformer` so cross-validation refits it per fold. See [practical workflow](notes/practical-workflow.md#from-the-reference-course-preprocessing-patterns-from-the-practical-notebooks).

### Temporal leakage

- **Failure mode:** features use future values: a rolling mean centred on the current row, a customer lifetime total that includes later purchases, or random splits on time-ordered data.
- **How it shows up:** backtests look great, live forecasts do not.
- **Fix:** compute features only from data available before the prediction time, and validate with forward-chaining splits. See [time series basics](notes/20-time-series-basics-for-ml.md#validation-the-most-important-part).

### Target-encoding leakage

- **Failure mode:** a category is replaced by the mean target of that category computed on all rows, so each row's own label is part of its feature. Rare categories are the worst: a category seen once gets exactly its own label.
- **How it shows up:** training score is high, validation score collapses; a pure-noise ID column looks predictive.
- **Fix:** out-of-fold target encoding with smoothing toward the global mean, fitted inside the training data. Unseen categories get the prior. See [feature engineering](notes/feature-engineering.md#1-target-encoding-frequency-encoding-and-their-leakage-risks) and [`code/24`](code/24_feature_engineering_pipeline.py).

### Duplicate rows across splits

- **Failure mode:** the same or near-identical rows appear in train and test, often after oversampling before the split or from repeated records.
- **Fix:** deduplicate before splitting, split before resampling, and group duplicates together.

## 2. Improper validation

### Shuffling time series

- **Failure mode:** random K-fold or a shuffled train/test split on ordered data lets the model train on the future and validate on the past.
- **Fix:** `TimeSeriesSplit` or walk-forward validation; keep a gap if labels or features overlap in time. See [`code/24`](code/24_feature_engineering_pipeline.py), section 3.

### Scaling or imputing on the full dataset

- **Failure mode:** `StandardScaler().fit_transform(X)` or `df.fillna(df.median())` before `train_test_split`. The mean, standard deviation or median includes test rows.
- **Fix:** split first, then `fit` on train and `transform` test; or wrap everything in a pipeline and call `cross_val_score` on the pipeline.

### Grouped data leakage

- **Failure mode:** several rows per patient, customer, device or session are split randomly, so the model recognises the entity rather than learning the pattern.
- **How it shows up:** cross-validation is strong, but performance on new entities is much worse.
- **Fix:** `GroupKFold` or `GroupShuffleSplit` on the entity ID so each entity is entirely in train or entirely in validation.

### Tuning on the test set

- **Failure mode:** choosing hyperparameters, features or thresholds by test score, repeatedly.
- **Fix:** tune on validation or cross-validation; use the test set once. With small data and heavy tuning, use nested cross-validation.

### One lucky split

- **Failure mode:** reporting a single train/test split on small data, where the score's standard error can exceed the difference between models.
- **Fix:** repeated or stratified cross-validation, and report the spread across folds.

## 3. Class imbalance pitfalls

### The accuracy trap

- **Failure mode:** 99% accuracy on 1% fraud by predicting "not fraud" for everyone.
- **Fix:** report the confusion matrix, precision, recall, F1, PR-AUC, balanced accuracy or MCC, and compare with the majority baseline.

### ROC-AUC vs PR-AUC

- **Failure mode:** ROC-AUC looks high because the false positive rate stays low when negatives are abundant, hiding many false alarms relative to true positives.
- **Fix:** for rare positives also report PR-AUC (baseline = prevalence) and precision at the operating threshold. ROC-AUC is still fine for ranking comparisons when classes are balanced.

### SMOTE before the split or before CV

- **Failure mode:** synthetic minority points are created from all rows, so validation rows are neighbours of synthetic training rows.
- **Fix:** resample only inside the training fold (`imblearn.pipeline.Pipeline`), or use class weights instead.

### Probabilities after resampling

- **Failure mode:** oversampling or undersampling changes the class prior, so predicted probabilities are inflated for the minority class.
- **Fix:** recalibrate, or apply prior correction. See [worked example 13](docs/WORKED_EXAMPLES.md#13-correcting-probabilities-after-undersampling).

### Stratification

- **Failure mode:** plain K-fold on rare classes gives folds with very few or zero positives.
- **Fix:** stratified splits for classification.

## 4. Misreading feature importance, p-values and coefficients

### Impurity importance favours high-cardinality features

- **Failure mode:** the default `feature_importances_` of trees and forests (mean decrease in impurity) is computed on training data and gives more credit to continuous or high-cardinality features, which offer more split points. A random ID can rank high.
- **Fix:** use permutation importance on held-out data, and check stability across folds. Correlated features share or steal importance from each other, so interpret groups together.

### Importance is not causation

- **Failure mode:** "feature X is important, so changing X will change the outcome."
- **Fix:** importance describes the fitted model, not interventions. Causal claims need experiments or causal methods. See [causal inference](notes/19-causal-inference-and-uplift.md).

### p-values in regression

- **Failure mode:** treating a small p-value as proof of importance or a large one as proof of no effect; comparing p-values across features as an importance ranking.
- **Facts:** a p-value assumes the model and its assumptions; it depends on sample size; many tests produce false positives; collinearity inflates standard errors and p-values.
- **Fix:** look at effect sizes and confidence intervals, correct for multiple testing when screening many features, and separate explanation from prediction.

### Unstable coefficients under multicollinearity

- **Failure mode:** two highly correlated predictors produce huge coefficients with opposite signs that flip with small data changes.
- **Check:** $\text{VIF}_j = \frac{1}{1 - R_j^2}$; values above about 5–10 indicate a problem for interpretation.
- **Fix:** drop or combine redundant features, use ridge regression, or avoid interpreting individual coefficients. Predictions can still be accurate.

### Coefficients on different scales

- **Failure mode:** comparing raw coefficient magnitudes across features measured in different units.
- **Fix:** standardise features before comparing magnitudes, and remember coefficients are conditional on the other variables in the model.

## 5. Overfitting vs underfitting signals

| Signal | Underfitting (high bias) | Overfitting (high variance) |
|---|---|---|
| Training error | high | very low |
| Validation error | high, close to training error | much higher than training error |
| Learning curve | both curves high and flat; more data does not help | large gap that shrinks as data grows |
| Effect of more capacity | helps | hurts validation |
| Effect of stronger regularisation | hurts | helps up to a point |

- **Diagnostics:** plot training and validation error against model complexity (validation curve) and against training size (learning curve).
- **Underfitting fixes:** add informative features or interactions, use a more flexible model, reduce regularisation, train longer.
- **Overfitting fixes:** more data, regularisation, simpler model or pruning, bagging, early stopping, fewer or better-validated features.
- **Trap:** a model can overfit the validation set through repeated tuning. Keep a final test set.
- See [overfitting and underfitting](notes/overfitting-underfitting.md) and the [bias–variance diagram](VISUAL_DIAGRAMS.md#1-biasvariance-tradeoff-and-diagnostic-flow).

## 6. Calibration and threshold traps

### Probabilities vs scores

- **Failure mode:** treating decision scores (SVM margins, uncalibrated tree votes) or probabilities from resampled data as true probabilities.
- **Fix:** check a reliability diagram; calibrate with Platt scaling or isotonic regression on held-out predictions if decisions use the probability itself (expected value, risk, cost). Ranking metrics such as ROC-AUC do not need calibration.

### ECE details

- **Failure mode:** reporting ECE without stating the bin count or binning scheme; equal-width bins can hide miscalibration in sparse regions.
- **Fix:** state bins, show the reliability diagram, and pair ECE with the Brier score. See [coding problem 10](interview_coding_from_scratch.md#10-expected-calibration-error-ece-and-reliability-bins).

### The default 0.5 cutoff under asymmetric costs

- **Failure mode:** using 0.5 when a false negative costs far more than a false positive (disease screening, fraud), or tuning the cutoff on the test set.
- **Fix:** pick the threshold on validation data by expected cost. With calibrated probabilities, $t^* = \frac{C_{FP}}{C_{FP} + C_{FN}}$: if a miss costs 9 times a false alarm, $t^* = 0.1$. See [note 21](notes/21-calibration-cost-multilabel-classical-vs-dl.md#2-cost-sensitive-learning-and-threshold-tuning).

### Threshold changes move precision and recall

- **Failure mode:** saying "precision dropped, so the model is worse" after lowering the threshold to gain recall.
- **Fix:** compare models with threshold-free curves, and compare thresholds for the same model on the precision–recall tradeoff.

## Quick self-check

1. Was every preprocessing step that learns from data fitted on training rows only?
2. Does the split respect time and groups?
3. Is any feature unavailable at prediction time?
4. Is the metric appropriate for the class balance and the cost of each error?
5. Was the threshold chosen on validation data?
6. Are probabilities calibrated if the decision uses them?
7. Are importance and coefficients interpreted with their known biases?
8. Was the test set used only once?

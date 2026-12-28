# Calibration, cost-sensitive thresholds, multi-label problems, and classical ML vs deep learning

Four short topics that come up in applied ML interviews and production work, collected in one place. Related: [metrics and validation](12-metrics-and-validation.md), [class imbalance](class-imbalance.md), [logistic regression thresholds](04-logistic-regression.md#threshold). Runnable checks: [`code/19`](../code/19_calibration_rare_class_and_uplift.py) (calibration and cost-based cutoffs) and [`code/23`](../code/23_from_scratch_ml_checks.py) (ECE from scratch).

## Contents

- [1. Calibration](#1-calibration)
- [2. Cost-sensitive learning and threshold tuning](#2-cost-sensitive-learning-and-threshold-tuning)
- [3. Multi-output and multi-label basics](#3-multi-output-and-multi-label-basics)
- [4. When classical ML still wins over deep learning](#4-when-classical-ml-still-wins-over-deep-learning)
- [Interview questions](#interview-questions)

## 1. Calibration

A classifier is **calibrated** if, among the cases it scores with probability $p$, about a fraction $p$ are actually positive. Calibration matters when the probability itself drives a decision: expected cost, pricing, risk scores, ranking by expected value, or combining model outputs.

**Reliability diagram.** Bin predictions by predicted probability. For each bin plot the mean predicted probability (x) against the observed fraction of positives (y). A calibrated model lies on the diagonal. Points below the diagonal mean overconfidence; points above mean underconfidence.

**Expected calibration error (ECE).** With bins $B_b$:

$$
\text{ECE} = \sum_{b=1}^{B} \frac{|B_b|}{n}\,\bigl|\,\text{acc}(B_b) - \text{conf}(B_b)\,\bigr|
$$

where $\text{conf}$ is the mean predicted probability in the bin and $\text{acc}$ the observed positive rate. ECE depends on the binning, so report the number of bins and show the diagram.

**Brier score.** Mean squared error of probabilities, $\frac{1}{n}\sum_i (p_i - y_i)^2$. It mixes calibration and discrimination (refinement), so use it alongside a reliability diagram.

**Which models are miscalibrated?** Logistic regression optimises log loss and is usually well calibrated. Naive Bayes tends to push probabilities toward 0 and 1. Random forests average votes that rarely reach extremes. Boosted trees and SVMs can be distorted; SVMs need Platt scaling to output probabilities at all. Resampling for imbalance shifts probabilities.

**Fixing calibration** on held-out predictions (a calibration set or cross-validated predictions, never the training predictions):

| Method | How | Use when |
|---|---|---|
| Platt scaling | fit a logistic regression on the model's scores | small calibration sets; sigmoid-shaped distortion |
| Isotonic regression | fit a non-decreasing step function | larger calibration sets; arbitrary monotone distortion; can overfit small samples |

In scikit-learn: `CalibratedClassifierCV(model, method="sigmoid")` or `method="isotonic"`. Calibration changes probabilities but, for a single monotone mapping, not the ranking, so ROC-AUC stays essentially the same.

## 2. Cost-sensitive learning and threshold tuning

Accuracy and the default 0.5 cutoff assume false positives and false negatives cost the same. Often they do not: missing a fraud or a disease can cost far more than a false alarm.

**Cost-sensitive learning** changes training: `class_weight='balanced'` or a custom weight per class makes errors on the costly class more expensive in the loss.

**Threshold tuning** keeps the trained model and moves the cutoff on predicted probabilities, chosen on validation data:

1. Compute validation probabilities.
2. For each candidate threshold, compute the confusion matrix and the expected cost $C_{FP}\,FP + C_{FN}\,FN$ (optionally minus benefits of true positives).
3. Pick the threshold with the lowest expected cost, or one that meets a business constraint such as "recall at least 90%".
4. Report the final result once on the test set.

**Closed form for calibrated probabilities.** If the costs depend only on the type of error, predict positive when

$$
p \cdot C_{FN} > (1 - p)\cdot C_{FP}
\quad\Longleftrightarrow\quad
p > t^* = \frac{C_{FP}}{C_{FP} + C_{FN}}.
$$

Example: if a false negative costs 9 and a false positive costs 1, $t^* = \frac{1}{1+9} = 0.1$. This assumes calibrated probabilities; otherwise choose the threshold empirically on validation data. See [worked example 14](../docs/WORKED_EXAMPLES.md#14-cost-based-cutoff).

## 3. Multi-output and multi-label basics

- **Multiclass:** one label per row out of $K > 2$ classes.
- **Multi-label:** each row can have several labels at once (a news article tagged politics and economy). Represent targets as a binary indicator matrix of shape $(n, L)$.
- **Multi-output (regression):** predict several numeric targets at once.

**Strategies for multi-label classification:**

| Strategy | Idea | Trade-off |
|---|---|---|
| Binary relevance | train one independent binary classifier per label | simple and parallel; ignores label correlations |
| Classifier chain | binary relevance, but each classifier also receives previous labels as features | captures label dependence; order matters; sequential |
| Label powerset | treat each distinct label combination as one class | captures dependence exactly; many rare combinations |
| Native multi-label | some models handle indicator matrices directly (trees, KNN, some linear models) | depends on the library |

scikit-learn wrappers: `MultiOutputClassifier`, `ClassifierChain`, `LabelPowerset`, `MultiOutputRegressor`.

**Metrics:**

- **Hamming loss:** fraction of wrong labels over all rows and labels. Lower is better.
- **Subset accuracy:** fraction of rows whose entire label set is exactly correct. Strict.
- **Micro F1:** pool TP, FP and FN over all labels; dominated by frequent labels.
- **Macro F1:** average F1 per label; gives rare labels equal weight.
- **Per-label thresholds:** tune a threshold per label on validation data when label frequencies differ.

## 4. When classical ML still wins over deep learning

- **Tabular data:** gradient-boosted trees (XGBoost, LightGBM, CatBoost) and well-regularised linear models usually match or beat neural networks on small-to-medium tabular datasets, with less tuning.
- **Small-to-medium data:** classical models have fewer parameters and stronger inductive biases, so they generalise better when rows are limited.
- **Latency and cost:** linear models and small tree ensembles train in seconds on CPUs and score quickly, which matters for batch scoring and cheap serving.
- **Interpretability:** coefficients, odds ratios and shallow trees are easy to explain; tree ensembles have mature explanation tools (permutation importance, SHAP). Regulated domains often require this.
- **Strong baselines and debugging:** a logistic regression or boosted tree baseline is fast to build and reveals leakage or data issues before investing in deep models.

Deep learning is the better default for unstructured data such as images, audio, raw text and long sequences, for very large datasets, and when learning representations or using pretrained models matters. See the deep learning repo in [related repositories](../README.md#related-repositories).

## Interview questions

1. What does it mean for a classifier to be calibrated, and how do you check it?
2. Platt scaling vs isotonic regression: when would you use each?
3. Why can a model have high ROC-AUC but poor calibration?
4. Derive the cost-based threshold $t^* = \frac{C_{FP}}{C_{FP} + C_{FN}}$.
5. Cost-sensitive training vs threshold tuning: what is the difference?
6. Multi-class vs multi-label: how do the targets and metrics differ?
7. Binary relevance vs classifier chains.
8. When would you choose gradient boosting over a neural network?

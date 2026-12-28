# 30-minute mock interviews

Four timed mock interviews. Each set mixes conceptual questions, one numerical question and one coding question, and adds up to 30 minutes. Answer out loud or on paper before opening the answer key. Score yourself with the rubric at the end.

Preparation: [master Q&A index](INTERVIEW_QA_MASTER_INDEX.md) · [canonical answers](INTERVIEW_QA_MASTER_INDEX.md#canonical-short-answers-35) · [gotchas](INTERVIEW_GOTCHAS.md) · [from-scratch coding](interview_coding_from_scratch.md).

## Contents

- [How to run a mock](#how-to-run-a-mock)
- [Set 1: Foundations, regression and leakage](#set-1-foundations-regression-and-leakage)
- [Set 2: Classification, metrics and imbalance](#set-2-classification-metrics-and-imbalance)
- [Set 3: Trees, ensembles and unsupervised learning](#set-3-trees-ensembles-and-unsupervised-learning)
- [Set 4: Applied case, calibration and production](#set-4-applied-case-calibration-and-production)
- [Scoring rubric](#scoring-rubric)

## How to run a mock

1. Set a timer for 30 minutes and keep to the time shown for each question.
2. Say conceptual answers in 1–2 minutes, as in a real interview; write numerical working; write code without running it first.
3. Open the answer key only after the set is finished.
4. Score each question with the rubric and note the weakest dimension to revise.

## Set 1: Foundations, regression and leakage

| Time | Type | Question |
|---|---|---|
| 4 min | Conceptual | 1. Explain the bias–variance tradeoff and how you would diagnose high bias vs high variance. |
| 4 min | Conceptual | 2. Ridge vs lasso: what does each penalty do, and when would you prefer one? |
| 4 min | Conceptual | 3. What is data leakage? Give three different ways it happens. |
| 4 min | Conceptual | 4. Why must scaling and imputation be fitted on training data only? |
| 6 min | Numerical | 5. A model has residual sum of squares 30 and total sum of squares 120. Compute $R^2$. If adding a useless predictor reduces RSS to 29, what happens to $R^2$ and roughly to adjusted $R^2$? |
| 8 min | Coding | 6. Write batch gradient descent for linear regression with an intercept in NumPy. |

<details><summary>Answer key</summary>

1. Expected error = bias² + variance + irreducible noise. High bias: training and validation error both high. High variance: low training error, large gap to validation error. Use learning curves and validation curves. See [canonical answer 1](INTERVIEW_QA_MASTER_INDEX.md#1-biasvariance-tradeoff-conceptual).
2. Ridge (L2) shrinks coefficients smoothly and keeps all features; good with many small effects and correlated features. Lasso (L1) can set coefficients to exactly zero, so it selects features, but picks arbitrarily among correlated ones. Scale features first. See [regularisation](notes/03-regularization.md).
3. Target leakage (feature recorded after the outcome), train–test contamination (preprocessing fitted on all rows), temporal leakage (future information or random splits on time series). Also target encoding computed on all rows. See [gotchas](INTERVIEW_GOTCHAS.md#1-data-leakage).
4. The mean, standard deviation or median computed with test rows carries information from the test set into training, making evaluation optimistic. Split first and use a `Pipeline`.
5. $R^2 = 1 - 30/120 = 0.75$. With RSS 29, $R^2 = 1 - 29/120 \approx 0.758$, so $R^2$ rises. Adjusted $R^2$ penalises the extra predictor and would usually stay the same or fall for a useless predictor.
6. See [coding problem 1](interview_coding_from_scratch.md#1-gradient-descent-for-linear-regression). Key points: add an intercept column, gradient $\frac{2}{n}X^\top(Xw - y)$, update $w \leftarrow w - \eta\,\text{grad}$, check against least squares.

</details>

## Set 2: Classification, metrics and imbalance

| Time | Type | Question |
|---|---|---|
| 4 min | Conceptual | 1. Why is logistic regression trained with log loss rather than MSE? |
| 4 min | Conceptual | 2. Precision vs recall: when do you prioritise each? |
| 4 min | Conceptual | 3. Your fraud model has 99% accuracy with 1% fraud. Is it good? |
| 4 min | Conceptual | 4. Why can SMOTE before cross-validation leak? |
| 6 min | Numerical | 5. For labels `[1, 0, 1, 1, 0, 0, 1, 0]` and predictions `[1, 0, 1, 0, 0, 1, 1, 0]`, compute the confusion matrix, precision, recall and F1. |
| 8 min | Coding | 6. Implement ROC-AUC from scores without libraries, handling ties. |

<details><summary>Answer key</summary>

1. Log loss is the negative log-likelihood of the Bernoulli model and is convex in the weights. MSE with a sigmoid is non-convex and has flat gradients when the sigmoid saturates.
2. Precision when false alarms are costly (spam filtering); recall when misses are costly (cancer screening, fraud). F1 balances them.
3. No. Always predicting "not fraud" also gives 99% accuracy. Check the confusion matrix, precision, recall, F1 and PR-AUC.
4. Synthetic minority points are interpolated from neighbours; if created before splitting, validation rows influence synthetic training points, inflating scores. Resample inside each training fold or use class weights.
5. TP = 3, FP = 1, FN = 1, TN = 3. Precision = 3/4 = 0.75, recall = 3/4 = 0.75, F1 = 0.75.
6. AUC is the probability that a random positive scores above a random negative, counting ties as one half; or use average ranks: $\frac{\sum_{i \in +} r_i - n_+(n_+ + 1)/2}{n_+ n_-}$. See [coding problem 8](interview_coding_from_scratch.md#8-precision-recall-f1-and-roc-auc).

</details>

## Set 3: Trees, ensembles and unsupervised learning

| Time | Type | Question |
|---|---|---|
| 4 min | Conceptual | 1. Bagging vs boosting: how are the learners built and what does each reduce? |
| 4 min | Conceptual | 2. Why can random forest impurity importance be misleading? |
| 4 min | Conceptual | 3. How do you choose K in K-means, and what are its limitations? |
| 4 min | Conceptual | 4. Why scale features before PCA or K-means? |
| 6 min | Numerical | 5. A node has 8 rows, 4 positive and 4 negative. Compute its Gini impurity and entropy (base 2). After a split, the children are pure. What is the impurity decrease? |
| 8 min | Coding | 6. Implement one K-means iteration (assign points, update centroids) in NumPy. |

<details><summary>Answer key</summary>

1. Bagging trains deep trees independently on bootstrap samples and averages them, reducing variance. Boosting trains shallow trees sequentially, each correcting previous errors, reducing bias. See [diagram](VISUAL_DIAGRAMS.md#3-decision-tree-split-and-ensembles-bagging-vs-boosting).
2. Impurity importance is computed on training data and favours continuous or high-cardinality features; correlated features share importance. Use permutation importance on held-out data.
3. Elbow of inertia and silhouette score, plus business usefulness. K-means assumes spherical, similar-size clusters, is sensitive to scaling, outliers and initialisation.
4. Features with large units dominate distances and variances, so clusters and components follow those units rather than structure.
5. Gini = $1 - (0.5^2 + 0.5^2) = 0.5$. Entropy = $-2 \times 0.5\log_2 0.5 = 1$. Pure children have impurity 0, so the decrease is 0.5 for Gini and 1 for entropy. See [coding problem 4](interview_coding_from_scratch.md#4-decision-stump-best-split-by-gini-and-entropy).
6. Compute squared distances to each centroid, assign by `argmin`, replace each centroid by the mean of its assigned points, keeping the old centroid if a cluster is empty. See [coding problem 5](interview_coding_from_scratch.md#5-k-means-one-iteration-and-the-full-loop).

</details>

## Set 4: Applied case, calibration and production

| Time | Type | Question |
|---|---|---|
| 5 min | Case | 1. Your churn model has AUC 0.95 offline but fails after deployment. How do you investigate? |
| 4 min | Conceptual | 2. What is probability calibration, and how do you fix a miscalibrated model? |
| 4 min | Conceptual | 3. How would you encode a categorical feature with 5,000 levels? |
| 3 min | Conceptual | 4. When would you choose gradient boosting over a neural network? |
| 6 min | Numerical | 5. A false negative costs 9 and a false positive costs 1. For calibrated probabilities, what threshold should you use? In a reliability bin, mean confidence is 0.89 and observed accuracy is 0.80 with 5 of 20 rows. What does this bin contribute to ECE? |
| 8 min | Coding | 6. Implement expected calibration error with equal-width bins. |

<details><summary>Answer key</summary>

1. Check leakage (target-derived features, preprocessing before split), split design (time or groups), training–serving skew, drift, label definition and metric mismatch. Compare offline and online feature values for the same records. See [case C1](interview/case_study_interview_qa.md#case-questions).
2. Calibrated means predicted probabilities match observed frequencies. Check a reliability diagram, ECE and Brier score. Fix with Platt scaling (small calibration sets) or isotonic regression (larger sets), fitted on held-out predictions. See [note 21](notes/21-calibration-cost-multilabel-classical-vs-dl.md#1-calibration).
3. Target encoding with out-of-fold computation and smoothing, or frequency encoding; embeddings if using a neural model. One-hot would create 5,000 sparse columns. See [feature engineering](notes/feature-engineering.md).
4. Tabular data, small-to-medium datasets, low latency or cost, interpretability requirements. See [note 21](notes/21-calibration-cost-multilabel-classical-vs-dl.md#4-when-classical-ml-still-wins-over-deep-learning).
5. $t^* = \frac{C_{FP}}{C_{FP} + C_{FN}} = \frac{1}{10} = 0.1$. Bin contribution = $\frac{5}{20} \times |0.80 - 0.89| = 0.25 \times 0.09 = 0.0225$.
6. Assign each probability to a bin, skip empty bins, compute weighted absolute gaps between accuracy and confidence. Put probability 1.0 in the last bin. See [coding problem 10](interview_coding_from_scratch.md#10-expected-calibration-error-ece-and-reliability-bins).

</details>

## Scoring rubric

Score each question from 0 to 2 on each dimension, then total. A question has at most 8 points; a set of 6 questions has at most 48.

| Dimension | 0 | 1 | 2 |
|---|---|---|---|
| Clarity | unclear or rambling | understandable but unstructured | crisp, structured, interview-length |
| Math / stats accuracy | wrong formula or reasoning | mostly right with small errors | correct formula, numbers and interpretation |
| Leakage and edge-case awareness | misses leakage or edge cases | mentions some | proactively checks splits, leakage, edge cases and assumptions |
| Code correctness | does not run or wrong result | runs with minor bugs | correct, handles edge cases, states complexity |

Guide: 85%+ ready for interviews; 65–84% revise weak topics using the linked notes; below 65% redo the relevant roadmap stages before the next mock.

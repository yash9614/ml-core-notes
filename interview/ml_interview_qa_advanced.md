# ML Interview Q&A — Advanced Round

Answered ML questions that go beyond the existing banks. Topics already covered in depth elsewhere — bagging vs boosting, OOB error, XGBoost hyperparameters, grid vs random search, ROC-AUC vs PR-AUC, naive Bayes variants, SMOTE — are not repeated; where a topic overlaps, the question here takes a different angle and links to the earlier answer.

**How to use:** answer each question out loud, then compare. Finish with the [rapid-fire revision](#rapid-fire-revision).

| Section | Questions |
|---|---|
| [Data preparation and leakage](#data-preparation-and-leakage) | M1–M8 |
| [Algorithms in depth](#algorithms-in-depth) | M9–M18 |
| [Dimensionality reduction and feature selection](#dimensionality-reduction-and-feature-selection) | M19–M24 |
| [Validation, tuning and metrics](#validation-tuning-and-metrics) | M25–M34 |
| [Unsupervised evaluation and production](#unsupervised-evaluation-and-production) | M35–M38 |

## Data preparation and leakage

**M1. What are MCAR, MAR and MNAR?**  
**MCAR (missing completely at random):** missingness is unrelated to any data, observed or not. **MAR (missing at random):** missingness depends on other observed columns but not on the missing value itself. **MNAR (missing not at random):** missingness depends on the missing value, for example high earners skipping an income question. The mechanism decides whether simple imputation is safe; MNAR often needs a missingness flag or domain handling.

**M2. Mean imputation vs median vs model-based imputation?**  
Mean is simple but distorts variance and correlations, and is pulled by outliers. Median is robust for skewed data. Model-based methods (KNN imputation, iterative/MICE imputation) use other features to estimate missing values and preserve relationships better, but cost more and must be fitted on training data only. For tree libraries with native missing-value handling, leaving values missing can work well.

**M3. Why add a missing-indicator column?**  
Because the fact that a value is missing can itself be informative (MNAR). A binary flag lets the model use that signal while the missing values are imputed. Gotcha: if missingness reflects a pipeline change, the flag may not generalise.

**M4. What are the main types of data leakage?**  
**Target leakage:** a feature contains information that would not be available at prediction time, or is derived from the target. **Train–test contamination:** preprocessing, feature selection or resampling fitted on all data before splitting, or duplicates across splits. **Temporal leakage:** using future data for past predictions. **Group leakage:** the same entity appears in train and test. Fix: fit every learned step inside a `Pipeline` on training folds only. See [book round 2, sampling and leakage](book_ml_questions_round2.md).

**M5. How do you detect leakage?**  
Suspiciously high validation scores, a feature with implausibly high importance, a feature computed after the outcome, and a big drop from offline to online performance. Review feature creation timestamps and logic with someone who knows the data.

**M6. Target encoding — what is it and what is its risk?**  
Replace each category with the mean target for that category. It handles high-cardinality categoricals without exploding dimensions, but leaks if computed on the full training set including the row itself, and overfits rare categories. Fixes: out-of-fold encoding, smoothing towards the global mean, and computing encodings only from training folds.

**M7. One-hot vs ordinal vs frequency encoding?**  
One-hot creates a binary column per category and suits nominal features with few categories. Ordinal encoding assigns integers and suits ordered categories, but implies an order for nominal ones in linear or distance models. Frequency encoding replaces a category by its count and suits high-cardinality features. Trees can sometimes use native categorical splits.

**M8. Standardisation vs normalisation (min-max) vs robust scaling?**  
Standardisation gives zero mean and unit variance: $z = (x - \mu)/\sigma$. Min-max scales to $[0, 1]$: $x' = (x - x_{min})/(x_{max} - x_{min})$, but is sensitive to outliers. Robust scaling uses the median and IQR: $(x - \text{median})/\text{IQR}$. All must be fitted on training data only.

## Algorithms in depth

**M9. What is probability calibration, and why does it matter?**  
A model is calibrated if, among predictions of about 70%, roughly 70% are actually positive. Ranking metrics like AUC ignore calibration, but decisions based on expected cost, pricing or risk need trustworthy probabilities. Check with a reliability (calibration) curve and the Brier score or log loss.

**M10. Platt scaling vs isotonic regression?**  
**Platt scaling** fits a sigmoid (logistic regression) on the model's scores; it is parametric and works with small calibration sets. **Isotonic regression** fits a non-decreasing step function; it is more flexible but can overfit small calibration sets. Fit calibration on held-out data or cross-validation folds, not on the training predictions. In scikit-learn: `CalibratedClassifierCV`.

**M11. Which models tend to be poorly calibrated?**  
Naive Bayes pushes probabilities towards 0 and 1 because of the independence assumption. SVMs output margins, not probabilities. Random forests average leaf proportions and can be pushed away from extremes. Boosted trees and neural networks can be overconfident. Logistic regression is usually reasonably calibrated.

**M12. How do kNN regression and classification differ, and how does k affect bias–variance?**  
Classification predicts by majority vote (or share) of the $k$ nearest neighbours; regression predicts their average. Small $k$ gives low bias and high variance (noisy boundaries); large $k$ smooths predictions, raising bias and lowering variance. Choose $k$ by cross-validation, often odd for binary classes to avoid ties. See [notes/05-knn.md](../notes/05-knn.md).

**M13. Distance-weighted vs uniform kNN?**  
Uniform weighting treats all $k$ neighbours equally. Distance weighting gives closer neighbours more influence, for example weight $1/d$, which can help when neighbours at different distances carry different information and reduces sensitivity to the choice of $k$.

**M14. Gini vs entropy — write the formulas.**  
$$\text{Gini} = 1 - \sum_k p_k^2, \qquad \text{Entropy} = -\sum_k p_k \log_2 p_k$$
Both measure node impurity and usually give similar trees; Gini avoids logarithms and is slightly cheaper. For regression trees, splits minimise variance or squared error.

**M15. What is stacking, and how is it different from bagging and boosting?**  
Stacking trains several different base models and a **meta-model** that learns how to combine their predictions. The meta-model must be trained on **out-of-fold** predictions of the base models to avoid leakage. Bagging averages similar models trained on bootstrap samples; boosting builds models sequentially to correct errors.

**M16. LightGBM and CatBoost vs XGBoost — what is different?**  
LightGBM grows trees leaf-wise (best-first), which can be faster and more accurate but can overfit small data, and uses histogram binning. CatBoost handles categorical features natively with ordered target statistics and uses ordered boosting to reduce prediction shift. All three are gradient boosting libraries; differences are mostly speed, categorical handling and defaults.

**M17. Why can correlated features mislead feature importance?**  
When features are correlated, importance can be split between them, making each look less important, and permutation importance can be small for a feature whose information is duplicated by another. Correlated features also make permutation create unrealistic combinations. Group correlated features or use conditional permutation / SHAP with care.

**M18. What are SHAP values, in one paragraph?**  
SHAP values attribute a prediction to features using Shapley values from cooperative game theory: each feature's contribution is its average marginal effect over all orderings of features. They give local (per-prediction) and global explanations that add up to the prediction minus the baseline. Gotcha: SHAP explains the model, not causality.

## Dimensionality reduction and feature selection

**M19. What is the curse of dimensionality?**  
As the number of dimensions grows, data becomes sparse, distances between points become more similar, and the amount of data needed to cover the space grows exponentially. Distance-based methods (kNN, K-means) suffer most. Remedies: feature selection, dimensionality reduction, regularisation, and more data.

**M20. PCA vs t-SNE vs UMAP?**  
**PCA** is linear, deterministic, preserves global variance and can transform new data. **t-SNE** and **UMAP** are non-linear methods mainly for visualisation; they preserve local neighbourhoods, and distances between clusters in the plot are not always meaningful. t-SNE results depend on perplexity and random seed; UMAP is usually faster and preserves more global structure.

**M21. Can PCA be used with the target variable?**  
No. PCA is unsupervised: it finds directions of maximum variance in the features, which may not be the directions most related to the target. Fit PCA on training features only, inside the pipeline.

**M22. Filter, wrapper and embedded feature selection?**  
**Filter:** rank features by statistics independent of the model (correlation, chi-square, mutual information). Fast, may ignore interactions. **Wrapper:** search subsets using model performance (forward/backward selection, RFE). Accurate but expensive. **Embedded:** selection happens during training (lasso, tree importance). A good balance, but depends on the model. All selection must happen inside cross-validation folds.

**M23. Why does lasso perform feature selection?**  
The L1 penalty $\lambda \sum_j |\beta_j|$ has a sharp corner at zero, so it can shrink some coefficients exactly to zero. Ridge (L2) shrinks coefficients towards zero but rarely to exactly zero. Gotcha: among correlated features, lasso tends to pick one arbitrarily.

**M24. Recursive feature elimination (RFE) — how does it work?**  
Train a model, drop the least important feature(s), retrain, and repeat until the desired number remains. Choose the number of features by cross-validation (`RFECV`). It is a wrapper method, so it is more expensive than filters.

## Validation, tuning and metrics

**M25. Cross-validation variants — when do you use each?**

| Variant | Use when |
|---|---|
| K-fold | General case, i.i.d. rows |
| Stratified K-fold | Classification, especially imbalanced classes |
| GroupKFold | Repeated entities (patients, users) must not cross folds |
| TimeSeriesSplit | Time-ordered data; train on the past, validate on the future |
| Leave-one-out (LOOCV) | Very small datasets; expensive and high variance |
| Nested CV | Tuning and estimating performance without optimistic bias |

**M26. What is nested cross-validation?**  
An outer loop estimates generalisation performance, and an inner loop tunes hyperparameters on the outer training folds. It avoids the optimistic bias of reporting the best tuned CV score. It costs more computation.

**M27. Walk-forward vs blocked time-series cross-validation?**  
Walk-forward (expanding or rolling window) trains on earlier data and validates on the next period, mimicking production. Blocked CV can use future blocks as training for earlier validation blocks, which can leak. Use gaps (embargoes) when features use rolling windows that overlap the validation period. See [notes/20-time-series-basics-for-ml.md](../notes/20-time-series-basics-for-ml.md).

**M28. Bayesian optimisation vs grid and random search?**  
Bayesian optimisation builds a surrogate model of the objective and chooses the next hyperparameters to try based on expected improvement. It often finds good settings with fewer trials, which helps when training is expensive. See grid vs random search in [questions.md](questions.md).

**M29. Log loss — write it and explain.**  
$$\text{LogLoss} = -\frac{1}{n}\sum_{i=1}^{n}\left[y_i \log p_i + (1 - y_i)\log(1 - p_i)\right]$$
It penalises confident wrong probabilities heavily (a confident wrong prediction has loss $\to \infty$). It evaluates probability quality, unlike accuracy or AUC.

**M30. What is the Brier score?**  
The mean squared error of predicted probabilities: $\frac{1}{n}\sum_i (p_i - y_i)^2$. Lower is better. It is less harsh than log loss on confident mistakes and is often used to assess calibration and accuracy of probabilities together.

**M31. MAPE, RMSLE and $R^2$ — when is each useful?**  
**MAPE** $= \frac{100}{n}\sum |\frac{y - \hat{y}}{y}|$ is easy to explain as a percentage, but explodes when $y$ is near zero. **RMSLE** is RMSE on $\log(1 + y)$ and penalises underprediction more, suiting skewed positive targets. **$R^2$** is the fraction of variance explained relative to predicting the mean; it can be negative for a model worse than the mean, and on test data should be computed against the test mean.

$$R^2 = 1 - \frac{\sum_i (y_i - \hat{y}_i)^2}{\sum_i (y_i - \bar{y})^2}$$

**M32. What is adjusted $R^2$?**  
$$\bar{R}^2 = 1 - (1 - R^2)\frac{n - 1}{n - p - 1}$$
It penalises adding predictors, so unlike $R^2$ it can decrease when an unhelpful feature is added.

**M33. MCC and balanced accuracy — why use them?**  
**Balanced accuracy** averages recall over classes, so the majority class does not dominate. **Matthews correlation coefficient (MCC)** uses all four confusion-matrix cells and stays informative on imbalanced data. Both complement precision, recall and PR-AUC.

**M34. Regularisation intuition — why does a penalty reduce overfitting?**  
A penalty discourages large coefficients, limiting how closely the model can fit noise. It trades a little bias for a larger drop in variance. The strength ($\lambda$, or `C`/`alpha` depending on the library) is chosen by cross-validation. See [notes/03-regularization.md](../notes/03-regularization.md).

## Unsupervised evaluation and production

**M35. How do you evaluate clustering without labels?**  
**Silhouette score:** compares within-cluster distance with nearest-cluster distance (higher is better). **Davies–Bouldin index:** lower is better. **Calinski–Harabasz index:** ratio of between- to within-cluster dispersion. Also check stability across seeds/samples and, most importantly, whether clusters are interpretable and useful.

**M36. If labels exist, how do you compare clusterings?**  
Adjusted Rand index (ARI) and normalised mutual information (NMI) compare cluster assignments with known labels while accounting for chance. Labels are rarely available in real clustering tasks.

**M37. Data drift vs concept drift vs covariate shift?**  
**Covariate shift:** the input distribution $P(X)$ changes but $P(y \mid X)$ stays the same. **Concept drift:** the relationship $P(y \mid X)$ changes. **Label shift:** $P(y)$ changes. Detect with feature distribution monitoring, prediction distribution monitoring, and performance tracking when labels arrive. See [notes/18-production-ml-and-monitoring.md](../notes/18-production-ml-and-monitoring.md).

**M38. How do you monitor a model in production?**  
Track input feature distributions and missing rates, prediction distributions, latency and errors, and business KPIs; track model metrics once labels arrive (labels can be delayed). Set alerts and a retraining policy, and keep versioned models for rollback.

## Rapid-fire revision

| Question | Answer |
|---|---|
| Missing depends on the missing value itself? | MNAR |
| Missing depends on observed columns only? | MAR |
| Calibrated probabilities mean? | Predicted $p$ matches observed frequency |
| Platt scaling fits? | A sigmoid on model scores |
| Isotonic regression fits? | A monotone step function |
| Small $k$ in kNN? | Low bias, high variance |
| Stacking meta-model trained on? | Out-of-fold base predictions |
| L1 penalty gives? | Sparse coefficients (feature selection) |
| L2 penalty gives? | Small, non-zero coefficients |
| Curse of dimensionality hurts most? | Distance-based methods |
| PCA uses the target? | No |
| Tune and evaluate without bias? | Nested CV |
| Time-ordered data split? | Forward in time |
| Log loss punishes? | Confident wrong probabilities |
| MAPE fails when? | Actuals near zero |
| Silhouette range? | $-1$ to $1$ |
| $P(X)$ changes, $P(y\mid X)$ fixed? | Covariate shift |
| $P(y \mid X)$ changes? | Concept drift |

---

Previous: [Statistics Interview Q&A](statistics_interview_qa.md) · Next: [Case-Study Interview Q&A](case_study_interview_qa.md)

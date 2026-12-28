# Metrics and Validation

Source: codebasics model evaluation exercises (heart failure + hotel reservations) + core concepts.  
**Industrial relevance, intuition, and practical patterns added.**

## Classification Metrics – Intuition

- **Accuracy**: fraction of correct predictions. Misleading when one class dominates (e.g., 99% accuracy on 1% fraud is useless).
- **Precision** = TP / (TP + FP): of the things you flagged as positive, how many were actually positive? Critical when false alarms are expensive (spam filtering, medical alerts).
- **Recall** = TP / (TP + FN): of all actual positives, how many did you catch? Critical when misses are expensive (fraud, disease detection, safety).
- **F1**: harmonic mean of precision and recall. Good single number when you care about both.
- **ROC-AUC**: measures ranking quality across all thresholds. Can look good even on rare positives.
- **PR-AUC**: focuses on the positive class. Prefer this for fraud, churn, and rare-event problems.
- **Log loss**: penalizes confident wrong predictions. Sensitive to calibration.

## Precision-Recall Tradeoffs

Precision and recall usually move in opposite directions as you change the decision threshold:
- Lower threshold → more positives predicted → higher recall, lower precision
- Higher threshold → fewer positives predicted → higher precision, lower recall

| Scenario | Priority | Why |
|----------|----------|-----|
| Fraud detection | High recall | Missing fraud is expensive |
| Spam filtering | High precision | False positives annoy users |
| Medical screening | High recall | Missing a disease is dangerous |
| Marketing / recommendations | Often precision | Don’t spam users with irrelevant offers |

Default threshold of 0.5 is almost never optimal. Choose the operating point that matches the business cost of errors.

### Practical pattern (threshold tuning — use validation set, not test)

```python
from sklearn.metrics import precision_recall_curve, classification_report
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# Proper split: train / validation / test
X_train_val, X_test, y_train_val, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, test_size=0.25, random_state=42, stratify=y_train_val)
# Now ~60% train, 20% val, 20% test

model.fit(X_train, y_train)

# Tune threshold on validation set
y_prob_val = model.predict_proba(X_val)[:, 1]
precisions, recalls, thresholds = precision_recall_curve(y_val, y_prob_val)

# Find threshold that maximizes F1 on validation
f1_scores = 2 * (precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-10)
best_idx = f1_scores.argmax()
best_threshold = thresholds[best_idx]
print(f"Best threshold (max F1 on validation): {best_threshold:.3f}")

# Final evaluation on untouched test set
y_prob_test = model.predict_proba(X_test)[:, 1]
y_pred_test = (y_prob_test >= best_threshold).astype(int)
print("Test set results:")
print(classification_report(y_test, y_pred_test))
```

**Industrial notes**:
- Threshold selection is a business decision. Model the probabilities well, then pick the operating point with stakeholders.
- Always evaluate precision and recall on the original (imbalanced) distribution — never on a resampled training set.
- In production, monitor precision and recall separately; they can drift independently when the data distribution changes.
- Prefer PR-AUC over ROC-AUC when the positive class is rare.
- Never tune the threshold (or any hyperparameter) on the final test set.

### Practical pattern (compare models with ROC — example)

```python
from sklearn.metrics import classification_report, roc_auc_score, roc_curve
import matplotlib.pyplot as plt

# Assume models are fitted on training data only
models = {
    "GaussianNB": GaussianNB(),
    "SVM-Linear": SVC(kernel="linear", probability=True),
    "XGBoost": XGBClassifier(random_state=42)
}

plt.figure(figsize=(8, 6))
for name, model in models.items():
    model.fit(X_train, y_train)
    y_prob = model.predict_proba(X_test)[:, 1]  # test only for final comparison
    auc = roc_auc_score(y_test, y_prob)
    print(f"{name} AUC: {auc:.3f}")
    print(classification_report(y_test, model.predict(X_test)))
    
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")

plt.plot([0, 1], [0, 1], "k--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.title("ROC Curves (final test set)")
plt.show()
```

## Cross-Validation – Intuition

One train/test split can be lucky or unlucky. K-fold averages performance across multiple splits.

- **K-Fold**: every sample is tested exactly once. Good default.
- **Stratified K-Fold**: preserves class distribution in every fold. Essential for imbalanced data.
- **Time series**: never shuffle. Use rolling or expanding windows.

### Practical pattern (hotel – K-Fold vs Stratified)

```python
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score

kf = KFold(n_splits=7, shuffle=True, random_state=42)
skf = StratifiedKFold(n_splits=7, shuffle=True, random_state=42)

nb = GaussianNB()
print("K-Fold accuracy:", cross_val_score(nb, X, y, cv=kf, scoring="accuracy").mean())
print("Stratified K-Fold accuracy:", cross_val_score(nb, X, y, cv=skf, scoring="accuracy").mean())
```

## Hyperparameter Search – Intuition

- **GridSearchCV**: tries every combination. Exhaustive but slow on large spaces.
- **RandomizedSearchCV**: samples a fixed number of combinations. Much faster and usually good enough.
- Always keep a completely untouched final test set. Never tune on it.

### Practical pattern

```python
from sklearn.model_selection import RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier

param_grid = {
    "n_estimators": [50, 100],
    "max_depth": [5, 10, None]
}

# Tune on training data only (or use a nested CV approach)
search = RandomizedSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid,
    n_iter=10,
    cv=5,
    scoring="roc_auc",
    random_state=42
)
search.fit(X_train, y_train)
print("Best params:", search.best_params_)
print("Best CV score:", search.best_score_)

# Final evaluation on held-out test set
print("Test ROC-AUC:", roc_auc_score(y_test, search.predict_proba(X_test)[:, 1]))
```

## Industrial relevance

- Define the primary metric with the business **before** modeling. Translate model metrics into cost or revenue impact.
- For imbalanced problems (fraud, medical, churn), report precision, recall, F1, or PR-AUC — never rely on accuracy alone.
- Always use stratified splits and pipelines so preprocessing is fit only on training data.
- Prefer RandomizedSearchCV (or Optuna) over full GridSearchCV for large search spaces.
- Monitor both model metrics and business metrics in production. Segment performance by customer type, geography, or time.
- Threshold selection is a business decision, not a modeling one. Tune it on a validation set using cost trade-offs.

## From the book: Practical Statistics for Data Scientists, ch. 5 and 6

Book summaries: [ch. 5](../docs/book_notes/practical_statistics_for_data_scientists/ch5-classification.md), [ch. 6](../docs/book_notes/practical_statistics_for_data_scientists/ch6-statistical-machine-learning.md), [foundations](../docs/book_notes/practical_statistics_for_data_scientists/00-foundations-for-ml.md).

- **Specificity** (true negative rate) is the book's partner to recall; the ROC curve plots recall against 1 − specificity.
- **AUC as a probability:** the chance a random positive outranks a random negative ([`code/07`](../code/07_classification_metrics.py) computes it three ways).
- **Lift and gains** by decile answer "how much better than random is targeting the top 10%?"
- **Uplift** is different: it models the change a treatment causes per individual.
- **Bootstrap a metric** to get its confidence interval, and use **target shuffling** to check the model beats noise ([`code/14`](../code/14_bias_variance_and_resampling.py)).
- Math: [ML_MATH §17–§19](../docs/ML_MATH.md#17-evaluation-metrics).
- **Round 2:** confusion matrix, $F_1$ and AUC by counting pairs ([example 8](../docs/WORKED_EXAMPLES.md#8-confusion-matrix-f1-and-auc)); A/B z-test and sample size ([example 15](../docs/WORKED_EXAMPLES.md#15-ab-test-z-test-and-sample-size)); leakage, grouped CV, bootstrap and multiple testing: [`code/16`](../code/16_sampling_leakage_experiments.py); PR-AUC, calibration and uplift: [`code/19`](../code/19_calibration_rare_class_and_uplift.py).

## From the reference course: types of cross-validation

Source: `Types+Of+Cross+Validation.pdf`, `MSE,RMSE,MAE.pdf`, `5.3-Performance+Metrics.txt`, `7-Performance+Metrics.pdf`.

The slides split the data into train, validation and test, and tune hyperparameters on the validation part. The CV variants they list:

| Method | How it works | When to use |
|---|---|---|
| Holdout | one train / validation split | quick check, large datasets |
| K-fold | split into $k$ folds; train on $k-1$, validate on the remaining one, rotate; average the $k$ scores | default |
| Leave-one-out (LOOCV) | $k = n$: each fold leaves out one row | very small datasets; expensive, and high variance of the estimate |
| Stratified K-fold | each fold keeps the class proportions of the whole data | classification, especially imbalanced |
| Time series CV | train on the past, validate on the next period, then expand the training window forward | ordered data; never shuffle |

In the slides' example of K-fold on 500 rows, each fold holds out 100 rows. LOOCV on the same data would do 500 fits.

**Regression metrics recap from the slides.** $\text{MAE} = \frac{1}{n}\sum |y_i - \hat{y}_i|$, $\text{MSE} = \frac{1}{n}\sum (y_i - \hat{y}_i)^2$, $\text{RMSE} = \sqrt{\text{MSE}}$. MSE and RMSE punish large errors more than MAE; RMSE is in the units of the target.

## Diagram: cross-validation and leakage prevention

```mermaid
flowchart TD
    A["Full dataset"] --> B["Hold out test set first"]
    B --> C["Training and validation portion"]
    B --> T["Test set: used once at the end"]
    C --> K["Split into K folds"]
    K --> F["For each fold: fit preprocessing and model on other folds only"]
    F --> V["Score on the held-out fold"]
    V --> M["Average score across folds"]
    M --> S["Choose model, hyperparameters, threshold"]
    S --> R["Refit pipeline on all training data"]
    R --> T
    T --> FIN["Final unbiased estimate"]
    LK["Leakage: scaler, encoder or feature selection fitted before splitting"] -.-> F
```

## Interview questions

1. Why is accuracy a bad metric for imbalanced classification? What should you use instead?
2. Explain precision vs recall. Give a business example for each.
3. What is the difference between ROC-AUC and PR-AUC? When does PR-AUC matter more?
4. Why is Stratified K-Fold preferred over regular K-Fold for classification?
5. What is the difference between GridSearchCV and RandomizedSearchCV? Which would you use in practice and why?
6. How do you choose the decision threshold in a real system?
7. What is data leakage in cross-validation and how do you prevent it?
8. Walk through comparing three models using ROC curves and classification reports.
9. How would you evaluate a model that will be used for real-time fraud detection?
10. Explain the precision-recall tradeoff. How does changing the decision threshold affect each? When would you optimize for one over the other?

# Case-Study and Scenario Interview Q&A

Open-ended product, debugging and metric-choice questions, answered with a structured approach you can reuse in an interview: clarify the goal, choose the metric, check data and evaluation, then propose an experiment. The Spot-the-Bug scenarios continue the numbering from [codebasics answered questions](codebasics_interview_qa_answers.md#spot-the-bug--debugging-scenarios) (S1–S12).

| Section | Items |
|---|---|
| [Case questions](#case-questions) | C1–C12 |
| [Spot the Bug — continued](#spot-the-bug--continued) | S13–S20 |
| [Rapid-fire revision](#rapid-fire-revision) | 12 one-liners |

## A framework for case questions

```mermaid
flowchart LR
    A[Clarify goal and constraints] --> B[Define success metric and guardrails]
    B --> C[Check data, labels and leakage]
    C --> D[Baseline model and offline evaluation]
    D --> E[Online test / A-B experiment]
    E --> F[Monitor drift and business impact]
    F -.-> C
```

## Case questions

**C1. Your model has great offline metrics but performs badly online. What do you check?**  
1. **Leakage:** features computed after the outcome, or preprocessing fitted before the split. 2. **Split mismatch:** random split on time or grouped data. 3. **Training–serving skew:** different preprocessing, missing features or stale feature-store values online. 4. **Distribution shift:** production users differ from training data. 5. **Metric mismatch:** offline metric does not reflect the business goal. 6. **Bugs:** logging, joins, latency fallbacks. Compare online feature values with offline ones for the same records.

**C2. An A/B test shows the new recommendation model increases clicks but revenue falls. What do you do?**  
Check data quality and sample ratio mismatch first. Then look at guardrail metrics: clicks may rise on cheap or clickbait items. Segment by user type and device, check novelty effects and duration, and decide on the primary business metric agreed before the test. Consider longer-term metrics such as retention.

**C3. Which metric would you choose for a spam filter, a cancer screening test, and a search ranking?**  
**Spam:** precision matters because false positives hide real mail; also track recall. **Cancer screening:** recall/sensitivity matters because missing a case is costly; accept more false positives. **Search ranking:** ranking metrics such as NDCG or MRR, plus engagement. Always tie metrics to the cost of each error.

**C4. The business wants to reduce churn. How would you approach it?**  
Define churn precisely (time window, inactivity vs cancellation). Build features from behaviour before the prediction date, avoid leakage from post-churn activity, and handle imbalance. Choose a metric based on intervention capacity (precision at top $k$). Remember prediction is not causation: to decide who to target, consider uplift modelling ([notes/19-causal-inference-and-uplift.md](../notes/19-causal-inference-and-uplift.md)).

**C5. You have a dataset with 500 features and 2,000 rows. What is your plan?**  
Start with simple baselines, use regularised linear models, remove constant and duplicate features, select features **inside** CV folds, consider PCA if interpretability is less important, and use nested or repeated CV for stable estimates. Watch for overfitting from repeated tuning.

**C6. Two models have nearly identical AUC. How do you choose?**  
Check confidence intervals or paired tests on CV folds; if indistinguishable, compare calibration, performance on important segments, latency, interpretability, maintenance cost, and stability over time. Prefer the simpler model if differences are within noise.

**C7. Your time-series forecast looked excellent in backtesting but fails in production. Why?**  
Possible causes: shuffled splits, features using future values (for example centred rolling means), using actual future covariates unavailable at forecast time, evaluating one step ahead when production forecasts further ahead, and regime changes. Backtest with walk-forward splits matching the production horizon.

**C8. A stakeholder says "the model is a black box; why did it reject this application?"**  
Provide local explanations (SHAP values, feature contributions), compare with similar approved cases, give the top contributing factors in plain language, and document global behaviour and fairness checks. Avoid implying causal reasons.

**C9. How would you detect whether a deployed model's performance has dropped if labels arrive 30 days late?**  
Monitor proxy signals: input drift, prediction distribution shifts, missingness, and business KPIs. Use delayed labels to compute true metrics later. Set thresholds based on historical variation, and investigate drift before retraining automatically.

**C10. You suspect a feature is a proxy for a protected attribute. What do you do?**  
Audit performance and error rates across groups, check correlations of features with protected attributes, evaluate fairness metrics relevant to the use case, consult policy/legal requirements, and consider removing or constraining proxy features. Document decisions.

**C11. The model's precision dropped after a threshold was tuned for recall. Is the model worse?**  
Not necessarily: precision and recall trade off through the threshold. Compare models at the same operating point or with threshold-independent metrics (PR curve), and choose the threshold from business costs.

**C12. How would you design an experiment to measure whether a discount increases sales?**  
Randomly assign comparable users or stores to discount and control, define the primary metric and duration in advance, compute sample size, avoid interference (for example shared inventory), and analyse the difference with confidence intervals. If randomisation is impossible, consider causal methods and state their assumptions.

## Spot the Bug — continued

**S13. Outlier removal before splitting**

```python
clean = df[df["income"] < df["income"].quantile(0.99)]
X_train, X_test, y_train, y_test = train_test_split(clean.drop(columns="income"), clean["income"])
```

**Bug:** the quantile is computed on all data, so test information influences preprocessing, and removing extreme test rows makes evaluation optimistic.  
**Fix:** split first, compute thresholds on training data, and decide whether test outliers should be evaluated at all.

**S14. Target encoding on the full dataset**

```python
df["city_enc"] = df.groupby("city")["target"].transform("mean")
X_train, X_test = train_test_split(df)
```

**Bug:** each row's encoding includes its own target, leaking the label.  
**Fix:** split first and compute encodings from training folds only, with out-of-fold encoding and smoothing.

**S15. PCA fitted before the split**

```python
X_pca = PCA(n_components=10).fit_transform(X)
X_train, X_test = train_test_split(X_pca)
```

**Bug:** components are learned using test rows.  
**Fix:** `Pipeline([("scale", StandardScaler()), ("pca", PCA(n_components=10)), ("model", model)])` fitted on training data.

**S16. Random K-fold on time-ordered data**

```python
scores = cross_val_score(model, X, y, cv=KFold(n_splits=5, shuffle=True))
```

**Bug:** future rows train the model that predicts the past.  
**Fix:** use `TimeSeriesSplit` and time-aware feature engineering.

**S17. Feature selection before cross-validation**

```python
X_sel = SelectKBest(k=20).fit_transform(X, y)
scores = cross_val_score(model, X_sel, y, cv=5)
```

**Bug:** selection sees all labels, including validation folds.  
**Fix:** put selection inside a `Pipeline` so it is refitted on each training fold.

**S18. Accuracy used to pick a threshold on imbalanced data**

```python
best_t = max(thresholds, key=lambda t: accuracy_score(y_val, proba >= t))
```

**Bug:** with rare positives, accuracy favours predicting the majority class.  
**Fix:** choose the threshold by expected cost, F1, or precision/recall targets on validation data.

**S19. Evaluating probabilities after resampling**

```python
X_bal, y_bal = SMOTE().fit_resample(X_train, y_train)
model.fit(X_bal, y_bal)
print(log_loss(y_test, model.predict_proba(X_test)[:, 1]))
```

**Bug:** resampling changes class priors, so the model's probabilities are shifted towards the positive class and no longer match the real prevalence (the test set itself is untouched).  
**Fix:** correct priors or calibrate on untouched validation data, and resample only inside training folds.

**S20. Tuning on the test set**

```python
for depth in [3, 5, 7, 9]:
    model = RandomForestClassifier(max_depth=depth).fit(X_train, y_train)
    print(depth, model.score(X_test, y_test))
```

**Bug:** choosing the depth by test score turns the test set into a validation set and gives an optimistic final estimate.  
**Fix:** tune with cross-validation or a validation set; evaluate once on the held-out test set.

## Rapid-fire revision

| Question | Answer |
|---|---|
| Offline good, online bad — first suspects? | Leakage, skew, shift, metric mismatch |
| Clicks up, revenue down? | Check guardrail metrics |
| Spam filter priority? | Precision |
| Screening test priority? | Recall |
| Ranking metric? | NDCG / MRR |
| Churn targeting needs? | Uplift, not just propensity |
| Many features, few rows? | Regularise, select inside CV |
| Labels delayed? | Monitor drift and proxies |
| Time series backtest? | Walk-forward |
| Threshold changes precision/recall? | Yes — trade-off |
| Test set used for tuning? | No |
| Encoding computed before split? | Leakage |

---

Previous: [ML Interview Q&A — Advanced Round](ml_interview_qa_advanced.md) · [Statistics Interview Q&A](statistics_interview_qa.md)

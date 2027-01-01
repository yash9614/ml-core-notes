# Case-Study and Scenario Interview Q&A

Open-ended product, debugging and metric-choice questions, answered with a structured approach you can reuse in an interview: clarify the goal, choose the metric, check data and evaluation, then propose an experiment. The Spot-the-Bug scenarios continue the numbering from [codebasics answered questions](codebasics_interview_qa_answers.md#spot-the-bug--debugging-scenarios) (S1–S12).

| Section | Items |
|---|---|
| [Case questions](#case-questions) | C1–C12 |
| [Spot the Bug — continued](#spot-the-bug--continued) | S13–S20 |
| [Portfolio Project Review](#portfolio-project-review--questions-interviewers-ask-about-your-own-projects) | P1–P13 |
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

## Portfolio Project Review — questions interviewers ask about your own projects

Interviewers often open a candidate's notebook or repo and probe the choices in it. The questions below are modelled on patterns seen in public portfolio projects: tabular classification (heart-disease and loan-approval notebooks), two-stage models, and K-means segmentation. Each answer says what a strong candidate would say, including when the honest answer is "I would change this".

**P1. Walk me through one of your projects end to end.**  
Give the business question, the data and its real size, the split strategy, preprocessing inside a pipeline, a baseline and the main model, the metric and why you chose it, the result with its uncertainty, and the limitations. Quote only numbers you measured, and make sure the README matches the notebook outputs.  
*Follow-up:* "Which of your numbers would change with a different seed?" On a test set of about 57 rows, accuracy moves in steps of roughly 1/57 ≈ 1.8%, so differences of a few points between models are noise.

**P2. Why did you apply SMOTE? The classes were close to balanced (for example 165 vs 138).**  
SMOTE is not needed for a mild imbalance. It mainly helps when the minority class is rare enough that the model ignores it. Try `class_weight='balanced'` or moving the decision threshold first, and compare with and without resampling on the same folds. If you do resample, keep it inside each CV fold (an imblearn `Pipeline`), because resampling changes predicted probabilities (see S19).  
*Follow-up:* "What if positives were 1%?" Use PR-AUC rather than ROC-AUC, class weights or threshold tuning by cost, and calibration if probabilities are used.

**P3. Your VIF table shows values like 40–67 for ordinary features. What do you conclude?**  
Check how VIF was computed before interpreting it. `statsmodels` `variance_inflation_factor` does not add an intercept, so features whose mean is far from zero (age, blood pressure, cholesterol) get inflated VIFs. Integer-coded categorical columns and the target column should not be in the matrix either. Add a constant, exclude the target, encode categoricals properly, and then read VIF. Multicollinearity mainly affects the interpretation of linear-model coefficients, not the predictions of tree ensembles.  
*Follow-up:* "Does correlation between features hurt a Random Forest?" Little for accuracy, but impurity importance gets split across correlated features, so use permutation importance on held-out data.

**P4. Your tuned model scores lower on the test set than the untuned baseline. What happened?**  
Tuning maximised the mean CV score on the training folds, and the CV winner need not win on one small test split. Report CV scores with their spread, compare models with repeated CV, and do not choose between models by test score.  
*Follow-up:* "You then ran 5-fold CV on the tuned model and got the same score as the grid search. Is that an independent estimate?" No. The hyperparameters were chosen to maximise those same folds, so the estimate is optimistically biased. Use nested CV to evaluate the whole tuning procedure.

**P5. A loan-approval classifier reports 98% accuracy and ROC-AUC 0.999. Are you suspicious?**  
Yes. Check for leakage (features recorded after the decision or derived from the label), duplicate rows across splits, and whether the label is almost a deterministic business rule, such as a credit-score cut-off. Compare against a one-feature baseline such as a threshold on the credit score. If the baseline matches, the complex model adds little.  
*Follow-up:* "Feature importance says the credit score has 0.74. What does that tell you?" It shows the model relies on that feature, not that the feature causes approval. Check permutation importance and the baseline.

**P6. How do you set `scale_pos_weight` in XGBoost?**  
It scales the gradient contribution of positive-class errors. To counter imbalance it is usually set to (negative count) / (positive count) when the *positive* class is the minority. If positives are the majority, that ratio is below 1 and down-weights the minority negatives, which is backwards. Often it is simpler to leave it at 1 and pick the threshold from business costs on validation data.  
*Follow-up:* "Class weights, resampling or threshold moving?" All shift the operating point. Threshold moving on calibrated probabilities is the most direct and does not change training.

**P7. You built a two-stage model: classify approval, then predict the loan amount for approved loans. What should you watch?**  
The amount is only meaningful for approved loans, so training the regressor on approved rows is reasonable. It is a hurdle-style setup: $P(\text{approved} \mid x)$ combined with $E[\text{amount} \mid \text{approved}, x]$. At inference the second stage runs on *predicted* approvals, so evaluate the combined pipeline. Training only on approved rows selects on the outcome, so the amount model describes approved applicants and may not hold for borderline cases. Also confirm whether an amount column is the requested amount (known at application) or the sanctioned amount (known after the decision). If it is sanctioned, using it to predict approval is leakage.  
*Follow-up:* "How would you report error for the amount?" MAE and RMSE in currency units, compared with a simple baseline such as predicting the median amount or a fixed multiple of income.

**P8. How would you turn approval probabilities into "low / medium / high risk" bands?**  
Check calibration first (reliability curve, Brier score), because bands on uncalibrated scores mislead. Set cut-offs from business costs or from observed outcome rates per band, and validate the bands on held-out data with a table of band vs actual outcome.  
*Follow-up:* "The middle band is almost empty. Why?" Random forests and boosted models often push probabilities towards 0 and 1. Look at the probability histogram and consider calibration.

**P9. In your segmentation, silhouette and Davies–Bouldin preferred K = 2, but you chose K = 3. How do you defend that?**  
Internal scores are guides, not decisions. Choosing K = 3 can be reasonable if it is stable and gives an actionable extra segment, but say so explicitly and show every metric for each K. A silhouette near 0.1 means very weak separation: the "segments" are slices along a gradient, such as seniority, rather than natural groups.  
*Follow-up:* "How do you test stability?" Rerun with different seeds, and recluster bootstrap or subsampled data and compare assignments with ARI. Seed checks alone miss sensitivity to the sample. ARI ignores cluster-ID numbering, so it can compare runs whose labels are permuted.

**P10. Why keep the outcome (for example attrition) out of the clustering features?**  
So it can be used afterwards as an external check that the segments differ on something that matters. A chi-square test of segment vs outcome tests association. Report an effect size such as Cramér's V alongside significance, and do not describe the result as prediction or causation.  
*Follow-up:* "You profiled segments by age and job level and called it independent validation, but those were dropped earlier because they correlate with income. Is that independent?" Not really. They largely restate the same gradient the clusters were built on.

**P11. Segment names are mapped to cluster IDs. What can break when you retrain?**  
K-means cluster IDs are arbitrary and can be permuted between fits, so names can silently swap. Match new clusters to old ones by centroid similarity (for example with the Hungarian algorithm on centroid distances), or assign names from profile rules. In production, track segment sizes and profiles per batch.  
*Follow-up:* "Pickle or another format for the saved pipeline?" Pickle and joblib depend on library versions and are unsafe to load from untrusted sources. Record the environment with the model.

**P12. You clustered employees using gender and marital status. Any concerns?**  
In HR and credit, segments or decisions built on protected or sensitive attributes can lead to discriminatory treatment. Check legal and policy requirements, rerun without those attributes and compare the segments, and document the decision. Also check whether proxies reintroduce them.  
*Follow-up:* "K-means on one-hot and ordinal features?" Euclidean distance is not natural for one-hot columns or ordinal survey scores, and results depend on scaling. Consider k-prototypes or Gower distance with hierarchical clustering, and transform skewed numeric features.

**P13. How would you deploy and monitor one of these models?**  
Save the whole pipeline, including preprocessing, with pinned library versions. Serve it behind an API with input validation, log inputs and predictions, monitor feature drift (PSI or KS) and the prediction distribution, measure performance when labels arrive, and plan retraining. Add fairness checks for credit or HR use.  
*Follow-up:* "What makes a portfolio project credible?" A reproducible setup, preprocessing fitted on training data only, honest evaluation, README numbers that match outputs, tests, a save/reload check, and a candid limitations section.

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

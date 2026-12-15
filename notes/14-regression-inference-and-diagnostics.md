# Regression inference and diagnostics

Source: *Practical Statistics for Data Scientists* ch. 4 ([chapter note](../docs/book_notes/practical_statistics_for_data_scientists/ch4-regression-and-prediction.md)). Builds on [02 linear regression](02-linear-regression.md). Math: [ML_MATH §3–§5](../docs/ML_MATH.md#3-regression-inference-standard-errors-intervals-r-squared). Code: [`code/01`](../code/01_linear_regression_inference.py), [`code/02`](../code/02_regression_diagnostics.py), [`code/03`](../code/03_model_selection_cv.py).

## Explain vs predict

The same least-squares fit serves two jobs. **Explanation** reads coefficients, standard errors and p-values, so it needs the assumptions and the right set of variables. **Prediction** only needs low error on new data, so it leans on cross-validation and holdout RMSE.

## Standard errors and intervals

- **Residual standard error** $\hat{\sigma}$ is RMSE adjusted for degrees of freedom. Coefficient standard errors come from $\hat{\sigma}^2 (X^\top X)^{-1}$.
- **t-statistic** = coefficient / standard error. A large $\lvert t\rvert$ (small p-value) means the coefficient is reliably non-zero *given the other variables in the model*.
- **Confidence interval** for the mean response vs **prediction interval** for one new value: the prediction interval adds the noise term, so it is always wider. In [`code/01`](../code/01_linear_regression_inference.py) the 95% CI for a 2,000 sq ft house is about ±5k while the prediction interval is about ±77k.
- The **bootstrap** gives nearly the same coefficient interval without any formula.

## Factor variables

- $P$ levels → $P-1$ dummies plus an intercept (reference coding). All $P$ dummies with an intercept is perfect multicollinearity (the dummy variable trap).
- High-cardinality factors: group levels (geography, frequency) or replace with a summary from an initial model, then bin.
- Ordered factors can often be a single numeric column.

## What can go wrong with coefficients

| Problem | Symptom | Check | Fix |
|---|---|---|---|
| Correlated predictors | unstable or wrong-sign coefficients | correlation matrix, VIF | drop or combine, ridge |
| Perfect multicollinearity | fit fails or NaN coefficients | rank of $X$ | remove the redundant column |
| Confounding (omitted variable) | spurious effect of an included variable | domain knowledge | add the confounder |
| Interaction missed | effect differs by group | residuals by group, interaction term | add `x1:x2` |
| Nonlinearity | curved partial residual plot | partial residual plot | polynomial, spline, GAM |

## Diagnostics

```mermaid
flowchart TD
    F[Fitted OLS model] --> R[Standardized residuals]
    F --> H[Leverage: hat values]
    R --> O{"abs residual > 2.5?"}
    H --> L{"h > 2(p+1)/n?"}
    O -->|yes| OUT[Outlier: check data, anomaly?]
    L -->|yes| HL[High leverage: unusual X]
    R --> C[Cook's distance]
    H --> C
    C --> I{"D > 4/(n-p-1)?"}
    I -->|yes| INF[Influential: refit with and without]
    R --> HS[Residual spread vs fitted]
    HS -->|fan shape| HET[Heteroskedasticity: robust SEs, transform, WLS]
```

- **Outliers** have large standardized residuals. They matter less for big-data prediction but often reveal data errors or genuine anomalies.
- **Leverage** measures how unusual a row's predictors are; **Cook's distance** measures how much the whole fit moves without the row. In [`code/02`](../code/02_regression_diagnostics.py) one planted point moves the slope from 2.04 to 1.40.
- **Heteroskedasticity** leaves coefficients unbiased but makes standard errors wrong. The Breusch–Pagan test checks it.
- **Residual normality** matters for p-values and intervals, not for prediction.

## Model selection

- Adding variables always lowers training RSS, so compare models with **AIC/BIC** or **cross-validated RMSE**.
- **Stepwise** (forward, backward, both) is a greedy search; it is quick but over-optimistic about the chosen model.
- **Penalized regression** (ridge, lasso, elastic net in [03](03-regularization.md)) is the continuous alternative and usually generalizes better.
- **Weighted regression** down-weights rows that should count less (older data, noisier measurements, aggregated rows).

## Interview questions

1. Prediction interval vs confidence interval? The prediction interval covers one new value and includes the residual noise, so it is wider.
2. Why $P-1$ dummies? With an intercept, $P$ dummies sum to the intercept column (perfect collinearity).
3. What is Cook's distance? The combined effect of leverage and residual size on the whole fit; large values mark influential rows.
4. Does heteroskedasticity bias the coefficients? No. It biases the standard errors and intervals.
5. Why can a coefficient flip sign when you add a variable? Correlation with the new variable, or the new variable was a confounder.

More: [book interview bank](../interview/book_ml_questions.md#ch-4-regression-and-prediction).

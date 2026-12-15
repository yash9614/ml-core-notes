# Ch 4 Regression and prediction

[Index](README.md) · Previous: [00 Foundations](00-foundations-for-ml.md) · Next: [Ch 5 Classification](ch5-classification.md)

Repo notes this extends: [02 linear regression](../../../notes/02-linear-regression.md), [03 regularization](../../../notes/03-regularization.md), [14 regression inference and diagnostics](../../../notes/14-regression-inference-and-diagnostics.md). Scripts: [01](../../../code/01_linear_regression_inference.py), [02](../../../code/02_regression_diagnostics.py), [03](../../../code/03_model_selection_cv.py), [04](../../../code/04_nonlinear_regression.py). Math: [ML_MATH §2–§5](../../ML_MATH.md#2-least-squares-and-the-normal-equation).

## Big picture

Regression answers two different questions: **is $X$ associated with $Y$, and how** (explanation), and **what will $Y$ be for a new record** (prediction). The fitting method is the same; what you check afterwards is different. For explanation you care about coefficients, standard errors and confounding. For prediction you care about holdout error.

```mermaid
flowchart LR
    D[Data] --> E[Encode factors<br/>P-1 dummies]
    E --> F[Fit by least squares]
    F --> A{Goal?}
    A -->|Explain| I[Coefficients, SEs,<br/>confounders, interactions]
    A -->|Predict| P[RMSE on holdout / CV,<br/>prediction intervals]
    F --> G[Diagnostics<br/>residuals, leverage, Cook's D]
    G -->|curvature| N[Polynomial, splines, GAM]
    G -->|influential rows| O[Investigate data / anomalies]
```

## Simple and multiple linear regression

- The model is $Y = b_0 + b_1 X_1 + \dots + b_p X_p + e$. **Fitted values** are the predictions on training rows; **residuals** are actual minus fitted.
- **Least squares** picks the coefficients that minimise the sum of squared residuals. It is fast and has a closed form, but it is sensitive to outliers.
- A coefficient is the expected change in $Y$ for a one-unit change in that predictor **with the other predictors held fixed**. That "held fixed" is why coefficients change when you add or remove correlated predictors.
- **Assessing the model:** RMSE (typical prediction error), residual standard error (same idea, divided by degrees of freedom), $R^2$ (share of variance explained), and the t-statistic / p-value per coefficient. For prediction, RMSE on held-out data matters most.
- **Cross-validation** is the book's main defence against overfitting: fit on $k-1$ folds, score the held-out fold, repeat.
- **Model selection:** adding predictors always lowers training RSS, so use a penalised criterion. **AIC** (and BIC, Mallows' $C_p$) adds a penalty per parameter. **Stepwise regression** adds or drops variables to improve AIC; it is convenient but it overfits to the search. **Penalised regression** (ridge, lasso) shrinks coefficients continuously instead of switching them on and off.
- **Weighted regression** gives some rows more influence, for example when rows are averages of different numbers of records, or when older records should count less.

## Prediction using regression

- **Do not extrapolate.** A model is only supported inside the range of its training data.
- A **confidence interval** covers the uncertainty in a coefficient or in the average $Y$ at given $X$. A **prediction interval** covers a single new value and adds the residual noise, so it is always wider. Data scientists usually want prediction intervals.
- The bootstrap gives both intervals without formulas: refit on resampled rows and, for prediction intervals, add a resampled residual.

## Factor (categorical) variables

- A factor with $P$ levels becomes $P - 1$ **dummy (indicator) variables** in a regression with an intercept; the dropped level is the reference. Using all $P$ dummies plus an intercept makes the columns perfectly collinear. (One-hot with all $P$ columns is fine for trees, KNN and penalised models.)
- Other codings: deviation coding compares each level with the overall mean; polynomial coding suits ordered factors.
- **Many levels** (zip codes) need consolidating: group by geography, or replace each level with a summary such as the median residual of an initial model, then bin.
- **Ordered factors** (ratings, size bands) can often enter as a single numeric column.

## Interpreting the regression equation

- **Correlated predictors** make individual coefficients unstable and sometimes the "wrong" sign, even when predictions are fine.
- **Multicollinearity** in the extreme (one predictor an exact combination of others) makes the fit impossible. Check VIF; drop or combine predictors, or use ridge.
- **Confounding variables** are important predictors left out of the model. Their effect leaks into included variables and creates spurious relationships. [`code/02`](../../../code/02_regression_diagnostics.py) shows an "ads" coefficient of 4.5 that drops to about zero once the confounder is added.
- **Interactions** are needed when the effect of one variable depends on another (house size matters more in an expensive zip code). Main effects plus interaction terms capture it.

## Regression diagnostics

- **Outliers:** rows with a large standardized residual. In big data they matter less for the fit, but they often reveal data errors or genuine anomalies, so regression doubles as an anomaly detector.
- **Influential values:** rows whose removal changes the fit a lot. **Leverage** (hat values) measures how unusual the predictors are; **Cook's distance** combines leverage and residual size.
- **Heteroskedasticity:** residual spread changes with the fitted value. Coefficients are still unbiased but standard errors and intervals are off, and it often hints at a missing variable.
- **Non-normal residuals** matter only for formal inference, not for prediction.
- **Partial residual plots** show the relationship between one predictor and the outcome after removing the others' effect. A curve in this plot says the predictor needs a nonlinear term.

## Polynomial and spline regression

- **Polynomial regression** adds $X^2, X^3, \dots$. It is still linear in the coefficients. High degrees wiggle and explode at the edges.
- **Splines** fit piecewise polynomials joined smoothly at **knots**. They bend locally without the edge blow-up of high-degree polynomials. [`code/04`](../../../code/04_nonlinear_regression.py) shows a degree-9 polynomial reaching extrapolation RMSE above 20 where a cubic spline stays near 0.5.
- **Generalized additive models (GAMs)** fit a smooth function per predictor and choose the knots and smoothness automatically, so they are a good way to *discover* the shape of a relationship before hand-coding a term.
- **Nonlinear regression** in the strict sense (coefficients inside a nonlinear function) needs iterative fitting and is used when theory gives the functional form.

## Key takeaways

1. Decide whether you are explaining or predicting; it changes which outputs you trust.
2. RMSE on held-out data and cross-validation beat in-sample $R^2$ and p-values for prediction.
3. Use $P-1$ dummies with an intercept; consolidate high-cardinality factors.
4. Correlated predictors and omitted confounders distort coefficients, not necessarily predictions.
5. Diagnostics are as useful for finding bad data and anomalies as for fixing the model.
6. Reach for splines or GAMs before high-degree polynomials.

Practice questions: [book interview bank, regression section](../../../interview/book_ml_questions.md#ch-4-regression-and-prediction).

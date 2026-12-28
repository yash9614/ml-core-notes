# Linear Regression

Source: Krish Naik materials (economic index, practical notebooks) + core concepts.  
**Industrial relevance and practical patterns added.**

**Exercise notebook:** [regression_ex1.ipynb](02-linear-regression/regression_ex1.ipynb)

## What it is

Fit a straight line (or hyperplane) that predicts a continuous number.

$$
\hat{y} = w_0 + w_1 x_1 + \cdots + w_p x_p
$$

Simple linear regression has one input. Multiple linear regression has many. “Linear” means linear in the **weights**, not that the raw feature must be a straight line.

## How the weights are found

Ordinary least squares minimizes the sum of squared residuals:

$$
J(w) = \sum_i (y_i - \hat{y}_i)^2
$$

Closed form (when $X^\top X$ is invertible):

$$
w = (X^\top X)^{-1} X^\top y
$$

Gradient descent is used when the matrix is large or singular.

### Practical pattern (replace placeholders with your data)

```python
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, root_mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# Example: replace with your CSV and column names
df = pd.read_csv("your_data.csv")
# Drop identifier or irrelevant columns as needed
# df = df.drop(columns=["id", "year"], errors="ignore")

X = df.drop("target_column", axis=1)   # replace target_column with your target
y = df["target_column"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("lr", LinearRegression())
])
pipe.fit(X_train, y_train)

y_pred = pipe.predict(X_test)
print("R²:", r2_score(y_test, y_pred))
print("MAE:", mean_absolute_error(y_test, y_pred))
print("RMSE:", root_mean_squared_error(y_test, y_pred))
```

## Assumptions that actually matter

- Relationship is roughly linear in the features you gave the model.
- Errors have roughly constant spread (homoscedasticity).
- Errors are independent (time series often breaks this).
- Features should not be perfect copies of each other (multicollinearity makes individual weights unstable).

## Reading the fit

- Coefficient: change in $y$ for a one-unit change in that feature, holding others fixed.
- $R^2$: fraction of variance explained. Adjusted $R^2$ penalizes extra features.
- Residual plot: curved pattern → linear form is wrong. Funnel shape → variance not constant.

## Regression metrics – quick reminder

- **MAE**: average absolute error. Robust to outliers. Same units as target.
- **MSE / RMSE**: penalizes large errors more. RMSE is in the same units as the target.
- **R²**: fraction of variance explained. Can be misleading if you keep adding features.

## Industrial relevance

- Still widely used as an interpretable baseline (pricing, risk scoring, forecasting when relationships are roughly linear).
- Coefficients can be explained to business stakeholders as “for every unit increase in X, Y changes by … holding other factors fixed.”
- Always check residual plots and VIF when the model will be used for interpretation rather than pure prediction.
- In production, monitor for multicollinearity changes and data drift that can make coefficients unstable.
- Prefer pipelines so scaling is consistent between training and serving.

## From the book: Practical Statistics for Data Scientists, ch. 4

Book summary: [ch. 4 note](../docs/book_notes/practical_statistics_for_data_scientists/ch4-regression-and-prediction.md). Deeper material is in [14 regression inference and diagnostics](14-regression-inference-and-diagnostics.md).

- **Explain vs predict.** Coefficients and p-values serve explanation; holdout RMSE and cross-validation serve prediction. Decide which you are doing before you read the output.
- **RSE vs RMSE.** The residual standard error divides by $n - p - 1$ instead of $n$; on big data they are nearly equal.
- **Prediction interval ≠ confidence interval.** The prediction interval for one new value adds the residual noise and is much wider ([`code/01`](../code/01_linear_regression_inference.py)).
- **Factor variables.** Use $P-1$ dummies with an intercept; consolidate high-cardinality levels; ordered factors can be one numeric column.
- **Confounders and interactions.** An omitted confounder creates spurious coefficients; an interaction term is needed when one variable's effect depends on another ([`code/02`](../code/02_regression_diagnostics.py)).
- **Weighted regression** gives rows different importance, for example by recency or by how many records a row aggregates.
- **Do not extrapolate** beyond the range of the training data.
- Math: [ML_MATH §2–§3](../docs/ML_MATH.md#2-least-squares-and-the-normal-equation).
- **Round 2:** the five-point fit with $R^2$, RSE, standard error, CI vs PI and leverage worked by hand: [worked example 1](../docs/WORKED_EXAMPLES.md#1-least-squares-r-squared-standard-errors-intervals-leverage). Weighted, robust (Huber) and factor-coded fits: [`code/17`](../code/17_weighted_robust_factor_regression.py).

## From the reference course: gradient descent by hand

Source: `1-Simple+Linear+Regression.pdf` and `linearregressionOLS.pdf` in the reference repo. The course derives gradient descent on a tiny example: three points that lie on the line $y = x$, so $x = y = (1, 2, 3)$, and a line through the origin, $\hat{y} = \theta_1 x$.

The cost used there is half the mean squared error (the $\tfrac{1}{2}$ cancels the 2 from the derivative):

$$
J(\theta_1) = \frac{1}{2m}\sum_{i=1}^{m}(\theta_1 x_i - y_i)^2, \qquad
\frac{\partial J}{\partial \theta_1} = \frac{1}{m}\sum_{i=1}^{m}(\theta_1 x_i - y_i)\,x_i
$$

| $\theta_1$ | $J$ | gradient |
|---|---|---|
| 0.0 | 2.333 | −4.667 |
| 0.5 | 0.583 | −2.333 |
| 1.0 | 0.000 | 0.000 |

The gradient is negative while the slope is too small, so the update $\theta_1 \leftarrow \theta_1 - \alpha \frac{\partial J}{\partial \theta_1}$ moves the slope up. With $\alpha = 0.1$:

| step | $\theta_1$ | $J$ |
|---|---|---|
| 1 | 0.4667 | 0.66370 |
| 2 | 0.7156 | 0.18879 |
| 3 | 0.8483 | 0.05370 |
| 5 | 0.9568 | 0.00434 |

The steps get smaller as the gradient shrinks, and $\theta_1$ settles at 1.000, the true slope.

- **Learning rate too large:** the steps overshoot and the cost can grow instead of fall. **Too small:** it converges, but slowly.
- **OLS vs gradient descent:** OLS solves for the weights in one shot (normal equation). Gradient descent is iterative; it is the route used when there are many features or the closed form is expensive.
- With an intercept the same update is applied to $\theta_0$ and $\theta_1$ together, using $\frac{\partial J}{\partial \theta_0} = \frac{1}{m}\sum (\hat{y}_i - y_i)$.
- Checked in [`code/21`](../code/21_krish_reference_worked_examples.py), section 1.

## Diagram: gradient descent loop

```mermaid
flowchart LR
    A["Start: weights w, learning rate eta"] --> B["Predict: y_hat = X w"]
    B --> C["Compute loss: MSE"]
    C --> D["Gradient: (2/n) X^T (X w - y)"]
    D --> E["Update: w = w - eta * gradient"]
    E --> F{"Loss converged or max epochs?"}
    F -- no --> B
    F -- yes --> G["Final weights: compare with least squares"]
    H["Learning rate too large: diverges"] -.-> E
    I["Features on different scales: slow zig-zag"] -.-> D
```

## Interview questions

1. Why squared error and not absolute error?
2. What does a large positive coefficient **not** mean?
3. How do you diagnose and handle multicollinearity?
4. How do you know the linear form is wrong? What do you look for in residual plots?
5. Explain the difference between $R^2$ and adjusted $R^2$.
6. Walk through building a linear regression pipeline with scaling and evaluation.
7. When would you prefer MAE over RMSE?
8. How would you handle a linear regression model used for pricing when features are correlated?

# Polynomial features, Ridge, Lasso, Elastic Net

Source: codebasics L1/L2 tutorial + exercises.  
**Exercise notebook:** [l1_l2_regularization.ipynb](03-regularization/l1_l2_regularization.ipynb)

## Polynomial regression

Still a linear model. You add columns such as $x^2$ and $x_1 x_2$, then fit ordinary weights. The curve bends. The math does not.

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=5)

poly = PolynomialFeatures(degree=3)
X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

model = LinearRegression()
model.fit(X_train_poly, y_train)
print(model.score(X_test_poly, y_test))
```

Split first, then expand. `PolynomialFeatures` only records the number of input columns, so fitting it before the split is usually harmless, but the habit matters: scalers, imputers and encoders do learn statistics from the data, and expanding inside a `Pipeline` keeps every step on the training side.

Degree too high memorizes the sample. Use a validation curve on the degree, not the training $R^2$.

## Why regularize

OLS will use a huge positive weight and a huge negative weight on two correlated features. Predictions can still look fine. The weights are nonsense, and a small data shift breaks them.

Add a penalty so weights stay small.

- **Ridge (L2)**: penalty $\lambda \|w\|_2^2$. Shrinks weights toward zero. Does not set them to zero. Better when many features matter a little.
- **Lasso (L1)**: penalty $\lambda \|w\|_1$. Can set weights to exactly zero. Does feature selection. Unstable when features are correlated: it picks one and drops the rest.
- **Elastic Net**: both penalties. The usual choice on wide, correlated tables.

$\lambda$ is the strength. sklearn exposes `alpha` on these models.

**Always scale features** before Ridge or Lasso. The penalty treats a weight of 3 on age the same as a weight of 3 on income.

### Practical code

```python
from sklearn.linear_model import Ridge, Lasso
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)  # learn mean and SD from training rows only
X_test_scaled = scaler.transform(X_test)        # apply the training statistics to the test rows

ridge = Ridge(alpha=1.0)
ridge.fit(X_train_scaled, y_train)
print("Ridge R²:", ridge.score(X_test_scaled, y_test))
print("Ridge coefs:", ridge.coef_)

lasso = Lasso(alpha=0.1)
lasso.fit(X_train_scaled, y_train)
print("Lasso R²:", lasso.score(X_test_scaled, y_test))
print("Lasso coefs (zeros show feature selection):", lasso.coef_)
```

Scaling before the split (`scaler.fit_transform(X)` on all rows) lets test rows influence the mean and standard deviation, which is leakage. A `Pipeline([("scaler", StandardScaler()), ("ridge", Ridge())])` does the split-safe version automatically inside cross-validation.

## From the book: Practical Statistics for Data Scientists, ch. 4 and 6

Book summaries: [ch. 4](../docs/book_notes/practical_statistics_for_data_scientists/ch4-regression-and-prediction.md), [ch. 6](../docs/book_notes/practical_statistics_for_data_scientists/ch6-statistical-machine-learning.md).

- **Model selection first.** The book introduces AIC, BIC, Mallows' $C_p$ and stepwise regression as the discrete way to control complexity; ridge and lasso are the continuous way. [`code/03`](../code/03_model_selection_cv.py) compares forward stepwise by AIC with RidgeCV and LassoCV on cross-validated RMSE.
- **Splines and GAMs beat high-degree polynomials** for curved relationships: they bend locally and do not explode at the edges ([`code/04`](../code/04_nonlinear_regression.py): degree-9 polynomial extrapolation RMSE about 21 vs about 0.5 for a cubic spline).
- **The same penalties appear in boosting.** XGBoost's `lambda` (L2) and `alpha` (L1) penalise leaf weights exactly the way ridge and lasso penalise coefficients.
- Math: [ML_MATH §9](../docs/ML_MATH.md#9-regularization-l2-l1-elastic-net).
- **Round 2:** ridge slope shrinking from 0.60 to 0.055 as $\lambda$ grows, by hand: [worked example 11](../docs/WORKED_EXAMPLES.md#11-ridge-shrinkage). Penalty comparison across model families: [algorithm comparison](../docs/ML_ALGORITHM_COMPARISON.md#regularization-knobs-across-families).

## From the reference course: the Algerian forest fires practical

Source: `Ridge Lassso Elastic Regression Practicals/` (cleaning notebook and model training notebook).

Cleaning and preparation steps the notebook does, in order:

1. Strip spaces from column names and cell values (the raw file has names like `" RH"`).
2. Find the row that separates the two regions in the file, label the regions, and drop that separator row.
3. Convert numeric columns stored as text to numbers, and encode `Classes` (`fire` / `not fire`) as 1 / 0. The target of the regression is `FWI`; `Classes` is used as a feature.
4. Drop columns that are identifiers or dates (`day`, `month`, `year`).
5. Split into train and test first. The correlation filter below is computed on `X_train` only, and the same columns are then dropped from `X_test`. After that, `StandardScaler` is fitted on the training part and applied to the test part.
6. Drop one of each pair of highly correlated features with a threshold chosen by domain expertise (the notebook uses 0.85):

```python
def correlation(dataset, threshold):
    col_corr = set()
    corr_matrix = dataset.corr()
    for i in range(len(corr_matrix.columns)):
        for j in range(i):
            if abs(corr_matrix.iloc[i, j]) > threshold:
                col_corr.add(corr_matrix.columns[i])
    return col_corr
```

7. Fit linear regression, then `Lasso`, `Ridge` and `ElasticNet`, and compare MAE, RMSE and $R^2$ on the test set. `LassoCV`, `RidgeCV` and `ElasticNetCV` pick `alpha` by cross-validation.

The filter only looks at the upper triangle of the correlation matrix, so each pair is checked once, and it keeps the earlier column. It ignores the target, so a dropped column can still have been predictive. Check test error after dropping. A small demo of the filter is in [`code/21`](../code/21_krish_reference_worked_examples.py), section 10.

**Tuning knobs the course uses:** `alpha` for Ridge, Lasso and Elastic Net, plus `l1_ratio` for Elastic Net (0 is Ridge, 1 is Lasso).

## Diagram: Ridge vs Lasso shrinkage

```mermaid
flowchart TD
    A["OLS coefficients: can be large and unstable"] --> B{"Add penalty"}
    B -- "L2 penalty" --> R["Ridge"]
    B -- "L1 penalty" --> L["Lasso"]
    R --> R1["Shrinks all coefficients toward zero"]
    R --> R2["Keeps every feature"]
    R --> R3["Shares weight among correlated features"]
    L --> L1["Can set coefficients exactly to zero"]
    L --> L2["Performs feature selection"]
    L --> L3["Keeps one of a correlated group"]
    S["Scale features before penalising"] -.-> B
```

## Interview questions

1. Ridge vs Lasso in one line? Ridge shrinks. Lasso can zero out.
2. Why scale? The penalty is on the weight, and the weight’s size depends on the feature’s unit.
3. Is polynomial regression nonlinear? Nonlinear in $x$, linear in the weights.
4. When would you choose Elastic Net over pure Lasso or Ridge?
5. How do you choose the regularization strength (`alpha`)? (Cross-validation / validation curve.)
6. What happens to coefficients as `alpha` → ∞ in Ridge? In Lasso?
7. Explain a situation where Lasso is preferable to Ridge for a business problem.
8. How does regularization help with multicollinearity?

# Demonstrates: linear regression fit, coefficient inference, and confidence vs prediction intervals.
# Note: notes/02-linear-regression.md and notes/14-regression-inference-and-diagnostics.md
"""Linear regression: fit, inference, confidence vs prediction intervals.

Book: Practical Statistics for Data Scientists, ch. 4 (simple and multiple
linear regression, prediction using regression). Synthetic data, runs offline.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LinearRegression

rng = np.random.default_rng(0)
n = 200
sqft = rng.uniform(500, 3500, n)
beds = rng.integers(1, 6, n)
noise_col = rng.normal(size=n)                      # a useless predictor
price = 50_000 + 120 * sqft + 8_000 * beds + rng.normal(0, 40_000, n)
X = pd.DataFrame({"sqft": sqft, "beds": beds, "noise": noise_col})

# 1) Normal equation by hand: w = (X^T X)^-1 X^T y  (solve, never invert explicitly)
Xd = np.column_stack([np.ones(n), X.values])
w = np.linalg.solve(Xd.T @ Xd, Xd.T @ price)
sk = LinearRegression().fit(X, price)
print("normal equation :", np.round(w, 2))
print("sklearn         :", np.round(np.r_[sk.intercept_, sk.coef_], 2))
assert np.allclose(w, np.r_[sk.intercept_, sk.coef_])

# 2) statsmodels gives standard errors, t-stats, p-values
ols = sm.OLS(price, sm.add_constant(X)).fit()
print(ols.summary().tables[1])

resid = price - ols.fittedvalues
rmse = np.sqrt(np.mean(resid**2))
rse = np.sqrt(np.sum(resid**2) / (n - X.shape[1] - 1))   # residual standard error
print(f"RMSE={rmse:,.0f}  RSE={rse:,.0f}  R2={ols.rsquared:.3f}  adjR2={ols.rsquared_adj:.3f}")

# 3) Confidence interval (mean response) vs prediction interval (one new house)
new = sm.add_constant(pd.DataFrame({"sqft": [2000.0], "beds": [3], "noise": [0.0]}), has_constant="add")
pred = ols.get_prediction(new).summary_frame(alpha=0.05)
print("mean CI   :", pred[["mean_ci_lower", "mean_ci_upper"]].round(0).values[0])
print("predict PI:", pred[["obs_ci_lower", "obs_ci_upper"]].round(0).values[0])
assert (pred.obs_ci_upper - pred.obs_ci_lower).iloc[0] > (pred.mean_ci_upper - pred.mean_ci_lower).iloc[0]

# 4) Bootstrap CI for the sqft coefficient (same idea, no formula)
boot = []
for _ in range(500):
    idx = rng.integers(0, n, n)
    boot.append(LinearRegression().fit(X.iloc[idx], price[idx]).coef_[0])
print("bootstrap 95% CI sqft:", np.round(np.percentile(boot, [2.5, 97.5]), 2),
      "| formula CI:", np.round(ols.conf_int().loc["sqft"].values, 2))

# Demonstrates: regression diagnostics: outliers, leverage, Cook's distance, heteroskedasticity, VIF, confounding and interactions.
# Note: notes/14-regression-inference-and-diagnostics.md
"""Regression diagnostics: outliers, leverage, influence, heteroskedasticity,
multicollinearity (VIF), confounding and interactions.

Book: ch. 4 (interpreting the regression equation, regression diagnostics).
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor

rng = np.random.default_rng(1)
n = 120
x = rng.uniform(0, 10, n)
y = 3 + 2 * x + rng.normal(0, 1 + 0.3 * x, n)       # noise grows with x -> heteroskedastic
x[0], y[0] = 25, 10                                   # one high-leverage, influential point
model = sm.OLS(y, sm.add_constant(x)).fit()
infl = model.get_influence()

stud = infl.resid_studentized_external
hat = infl.hat_matrix_diag
cooks = infl.cooks_distance[0]
print("most extreme studentized residual:", round(stud[np.argmax(abs(stud))], 2))
print("leverage of row 0: %.3f (avg leverage = p/n = %.3f)" % (hat[0], 2 / n))
print("Cook's distance row 0: %.2f (rule of thumb > 4/(n-p-1) = %.3f)" % (cooks[0], 4 / (n - 2)))
clean = sm.OLS(y[1:], sm.add_constant(x[1:])).fit()
print("slope with / without row 0:", round(model.params[1], 3), "/", round(clean.params[1], 3))

bp_stat, bp_p, _, _ = het_breuschpagan(clean.resid, clean.model.exog)
print(f"Breusch-Pagan p-value = {bp_p:.4f} (small -> heteroskedastic residuals)")

# Multicollinearity: two near-duplicate predictors blow up VIF and SEs
a = rng.normal(size=n)
df = pd.DataFrame({"a": a, "a_copy": a + rng.normal(0, 0.05, n), "b": rng.normal(size=n)})
Xc = sm.add_constant(df)
for i, col in enumerate(Xc.columns[1:], start=1):
    print(f"VIF {col:6s} = {variance_inflation_factor(Xc.values, i):8.1f}")

# Confounding: omit a variable that drives both x and y -> spurious coefficient
size = rng.normal(size=n)
ads = size + rng.normal(0, 0.5, n)
sales = 5 * size + rng.normal(size=n)                 # ads have NO real effect
d = pd.DataFrame({"ads": ads, "size": size, "sales": sales})
print("ads coef, size omitted :", round(smf.ols("sales ~ ads", d).fit().params["ads"], 2))
print("ads coef, size included:", round(smf.ols("sales ~ ads + size", d).fit().params["ads"], 2))

# Interaction: effect of x depends on group
g = rng.integers(0, 2, n)
yy = 1 + x * (1 + 2 * g) + rng.normal(size=n)
inter = smf.ols("yy ~ x * g", pd.DataFrame({"x": x, "g": g, "yy": yy})).fit()
print("interaction x:g coef (true 2):", round(inter.params["x:g"], 2))

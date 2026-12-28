# Demonstrates: weighted and robust regression, robust SEs, factor coding, interactions and collinearity.
# Note: notes/14-regression-inference-and-diagnostics.md
"""Regression details: weighted least squares, robust regression, robust
standard errors, factor coding (reference vs deviation), consolidating a
high-cardinality factor, interactions and correlated predictors.

Book: ch. 4 (weighted regression, factor variables, interpreting the
regression equation, regression diagnostics).
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

rng = np.random.default_rng(0)

# 1) Weighted regression: rows are averages of different numbers of records
n = 200
x = rng.uniform(0, 10, n); counts = rng.integers(1, 50, n)
y = 2 + 1.5 * x + rng.normal(0, 4 / np.sqrt(counts))                      # noise shrinks with the count
ols = sm.OLS(y, sm.add_constant(x)).fit(); wls = sm.WLS(y, sm.add_constant(x), weights=counts).fit()
print(f"OLS slope={ols.params[1]:.3f} SE={ols.bse[1]:.3f} | WLS slope={wls.params[1]:.3f} SE={wls.bse[1]:.3f} (truth 1.5)")

# 2) Robust regression (Huber) vs OLS when 5% of rows are corrupted
xr = rng.uniform(0, 10, 300); yr = 1 + 2 * xr + rng.normal(0, 1, 300)
bad = rng.choice(300, 15, replace=False); yr[bad] += rng.choice([-60, 60], 15)
ols_r = sm.OLS(yr, sm.add_constant(xr)).fit(); rlm = sm.RLM(yr, sm.add_constant(xr), M=sm.robust.norms.HuberT()).fit()
print(f"corrupted data: OLS slope={ols_r.params[1]:.2f}  Huber slope={rlm.params[1]:.2f} (truth 2.00)")

# 3) Heteroskedasticity: same coefficients, different (robust) standard errors
xh = rng.uniform(0, 10, 400) ** 2 / 10; yh = 2 * xh + rng.normal(0, 0.2 + xh)      # spread grows fast with x
m = sm.OLS(yh, sm.add_constant(xh)).fit(); mr = sm.OLS(yh, sm.add_constant(xh)).fit(cov_type="HC3")
print(f"slope={m.params[1]:.3f} (same either way); SE classical={m.bse[1]:.3f}  HC3 robust={mr.bse[1]:.3f}")

# 4) Factor coding: P-1 dummies (reference) vs deviation coding; the dummy trap
df = pd.DataFrame({"zone": rng.choice(["A", "B", "C", "D"], 800)})
effect = {"A": 0, "B": 5, "C": 10, "D": 20}
df["price"] = 100 + df.zone.map(effect) + rng.normal(0, 3, 800)
ref = smf.ols("price ~ C(zone, Treatment('A'))", df).fit()
dev = smf.ols("price ~ C(zone, Sum)", df).fit()
print("reference coding (A is baseline):", np.round(ref.params.values, 1), "-> intercept is mean of A")
print("deviation coding               :", np.round(dev.params.values, 1), "-> intercept is grand mean of group means")
D = pd.get_dummies(df.zone).astype(float); D.insert(0, "const", 1.0)
print("dummy trap: rank of [const + all 4 dummies] =", np.linalg.matrix_rank(D.values), "of", D.shape[1], "columns")

# 5) Consolidate a many-level factor using residual medians from a first-pass model
levels = [f"z{i:03d}" for i in range(150)]
lvl_eff = rng.normal(0, 30, 150)
big = pd.DataFrame({"sqft": rng.uniform(500, 3000, 6000), "zip": rng.choice(levels, 6000)})
big["price"] = 50 + 0.2 * big.sqft + pd.Series(lvl_eff, index=levels)[big.zip].values + rng.normal(0, 10, 6000)
first = smf.ols("price ~ sqft", big).fit(); big["resid"] = first.resid
med = big.groupby("zip").resid.median()
big["zip_group"] = pd.qcut(big.zip.map(med), 5, labels=False)
second = smf.ols("price ~ sqft + C(zip_group)", big).fit()
print(f"R2 sqft only={first.rsquared:.3f}; + 5 consolidated zip groups={second.rsquared:.3f} (instead of 149 dummies)")

# 6) Interaction, and why the main effect changes when it is included
xi = rng.normal(size=500); g = rng.integers(0, 2, 500)
yi = 1 + 1 * xi + 2 * g + 3 * xi * g + rng.normal(size=500)
d = pd.DataFrame({"x": xi, "g": g, "y": yi})
print("main effects only    x coef=%.2f (averages the two slopes 1 and 4)" % smf.ols("y ~ x + g", d).fit().params["x"])
fit_i = smf.ols("y ~ x * g", d).fit()
print("with interaction     x coef=%.2f (slope when g=0), x:g=%.2f (extra slope when g=1)" % (fit_i.params["x"], fit_i.params["x:g"]))

# 7) Correlated predictors: the individual coefficients wobble across bootstrap samples, the prediction does not
a = rng.normal(size=300); b = a + rng.normal(0, 0.1, 300); yc = a + b + rng.normal(0, 1, 300)
coefs, preds = [], []
for _ in range(300):
    i = rng.integers(0, 300, 300); Xc = np.c_[np.ones(300), a[i], b[i]]
    beta = np.linalg.lstsq(Xc, yc[i], rcond=None)[0]; coefs.append(beta[1:]); preds.append(beta @ [1, 1, 1])
coefs = np.array(coefs)
print(f"bootstrap SD of coef_a={coefs[:, 0].std():.2f}, coef_b={coefs[:, 1].std():.2f}, SD of sum a+b={coefs.sum(1).std():.2f}, SD of prediction at (1,1)={np.std(preds):.2f}")

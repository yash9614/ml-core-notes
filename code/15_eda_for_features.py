# Demonstrates: EDA for features: robust summaries, outliers, skew, transforms and correlation traps.
# Note: docs/book_notes/practical_statistics_for_data_scientists/01-eda-for-features.md
"""EDA for features: robust statistics, outliers, skew and transforms, QQ check,
correlation traps, 2-D binning and contingency tables.

Book: ch. 1 (estimates of location and variability, distributions, correlation,
two or more variables) and ch. 2 (normal and long-tailed distributions, QQ-plots).
Synthetic data, runs offline.
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score

rng = np.random.default_rng(0)

# 1) Location and spread: mean is fragile, median / trimmed mean / MAD are robust
income = np.r_[rng.lognormal(10.5, 0.5, 995), [5e6, 6e6, 8e6, 9e6, 1e7]]
mad = stats.median_abs_deviation(income, scale="normal")
print(f"mean={income.mean():,.0f} median={np.median(income):,.0f} trimmed(10%)={stats.trim_mean(income, 0.1):,.0f}")
print(f"std={income.std(ddof=1):,.0f} MAD(scaled)={mad:,.0f} IQR={np.subtract(*np.percentile(income, [75, 25])):,.0f}")
print(f"skew={stats.skew(income):.1f}  skew after log={stats.skew(np.log(income)):.2f}")

# 2) Three outlier rules disagree on skewed data
q1, q3 = np.percentile(income, [25, 75]); iqr = q3 - q1
z = (income - income.mean()) / income.std(ddof=1)
rz = (income - np.median(income)) / mad
print("flagged: |z|>3 ->", int((abs(z) > 3).sum()), "| robust z>3.5 ->", int((abs(rz) > 3.5).sum()),
      "| IQR rule ->", int(((income < q1 - 1.5 * iqr) | (income > q3 + 1.5 * iqr)).sum()))
print("on log scale, IQR rule flags:", int(((np.log(income) < np.percentile(np.log(income), 25) - 1.5 * stats.iqr(np.log(income)))
      | (np.log(income) > np.percentile(np.log(income), 75) + 1.5 * stats.iqr(np.log(income)))).sum()))

# 3) QQ-plot as a number: correlation between sorted data and normal quantiles
for name, x in {"normal": rng.normal(size=500), "long-tailed (t, 3 df)": rng.standard_t(3, 500), "lognormal": rng.lognormal(size=500)}.items():
    (_, _), (_, _, r) = stats.probplot(x, dist="norm")
    print(f"QQ correlation {name:22s} r={r:.4f}  kurtosis={stats.kurtosis(x):6.1f}")

# 4) A log transform can turn a bad linear fit into a good one
x = rng.lognormal(0, 1, 600); y = 3 * np.log(x) + rng.normal(0, 0.5, 600)
for label, feat in {"raw x": x, "log x": np.log(x)}.items():
    r2 = cross_val_score(LinearRegression(), feat.reshape(-1, 1), y, cv=5, scoring="r2").mean()
    print(f"CV R2 using {label:6s} = {r2:.3f}")

# 5) Correlation traps: outliers, nonlinearity, ranks
a = rng.normal(size=100); b = a + rng.normal(0, 0.5, 100)
print(f"clean: pearson={stats.pearsonr(a, b)[0]:.2f}")
a2, b2 = np.r_[a, 8.0], np.r_[b, -8.0]
print(f"one outlier: pearson={stats.pearsonr(a2, b2)[0]:.2f} spearman={stats.spearmanr(a2, b2)[0]:.2f}")
u = rng.uniform(-3, 3, 300); v = u**2 + rng.normal(0, 0.3, 300)
print(f"y=x^2: pearson={stats.pearsonr(u, v)[0]:.2f} (misses it) spearman={stats.spearmanr(u, v)[0]:.2f}")

# 6) Two or more variables: 2-D bins (hexbin analogue), contingency table, expected counts
xx = rng.normal(size=20000); yy = 0.6 * xx + rng.normal(0, 0.8, 20000)
H, _, _ = np.histogram2d(xx, yy, bins=6)
print("densest 2-D bin holds", int(H.max()), "of", len(xx), "points (use hexbin when scatterplots overplot)")
df = pd.DataFrame({"plan": rng.choice(["basic", "plus", "pro"], 1000, p=[.5, .3, .2])})
df["churn"] = rng.random(1000) < df.plan.map({"basic": .30, "plus": .20, "pro": .10})
ct = pd.crosstab(df.plan, df.churn)
chi2, p, dof, expected = stats.chi2_contingency(ct)
print(ct.to_string()); print(f"chi2={chi2:.1f} dof={dof} p={p:.2g}; expected counts for basic:", np.round(expected[0], 1))

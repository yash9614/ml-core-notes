# Demonstrates: polynomial terms vs splines, and why cross-validation decides the degree.
# Note: notes/03-regularization.md
"""Nonlinear regression: polynomial terms, splines, and why CV decides.

Book: ch. 4 (polynomial and spline regression, generalized additive models).
"""
import numpy as np
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, SplineTransformer, StandardScaler

rng = np.random.default_rng(2)
x = np.sort(rng.uniform(0, 10, 300))
y = np.sin(x) + 0.1 * x**1.5 + rng.normal(0, 0.3, 300)
X = x.reshape(-1, 1)

models = {
    "linear": LinearRegression(),
    "poly deg 3": make_pipeline(StandardScaler(), PolynomialFeatures(3), LinearRegression()),
    "poly deg 9": make_pipeline(StandardScaler(), PolynomialFeatures(9), LinearRegression()),
    "cubic spline, 8 knots": make_pipeline(SplineTransformer(n_knots=8, degree=3), LinearRegression()),
    "spline 30 knots + ridge (GAM-like smoothing)":
        make_pipeline(SplineTransformer(n_knots=30), RidgeCV(alphas=np.logspace(-3, 3, 20))),
}
cv = KFold(5, shuffle=True, random_state=0)
for name, m in models.items():
    rmse = -cross_val_score(m, X, y, cv=cv, scoring="neg_root_mean_squared_error").mean()
    print(f"{name:45s} CV RMSE = {rmse:.3f}")

# Extrapolation: train on x < 8, predict x in [8, 10]
tr, te = x < 8, x >= 8
for name in ["linear", "poly deg 9", "cubic spline, 8 knots"]:
    m = models[name].fit(X[tr], y[tr])
    err = np.sqrt(np.mean((m.predict(X[te]) - y[te]) ** 2))
    print(f"extrapolation RMSE beyond training range, {name:22s}: {err:.2f}")

# Demonstrates: model selection by stepwise AIC, k-fold cross-validation, RidgeCV and LassoCV.
# Note: notes/03-regularization.md
"""Model selection: stepwise by AIC, k-fold cross-validation, Ridge/Lasso.

Book: ch. 4 (model selection and stepwise regression, cross-validation) and
the regularization discussion in ch. 6 (XGBoost / penalized regression).
"""
import numpy as np
import statsmodels.api as sm
from sklearn.datasets import make_regression
from sklearn.linear_model import LassoCV, LinearRegression, RidgeCV
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = make_regression(n_samples=150, n_features=12, n_informative=4, noise=15, random_state=0)


def aic(cols):
    Xs = sm.add_constant(X[:, cols]) if cols else np.ones((len(y), 1))
    return sm.OLS(y, Xs).fit().aic


# Forward stepwise selection by AIC
chosen, remaining, best = [], list(range(X.shape[1])), aic([])
while remaining:
    scores = {c: aic(chosen + [c]) for c in remaining}
    c, s = min(scores.items(), key=lambda kv: kv[1])
    if s >= best:
        break
    chosen.append(c); remaining.remove(c); best = s
print("forward-stepwise picked:", sorted(chosen), "AIC=%.1f" % best)

cv = KFold(5, shuffle=True, random_state=0)
def cv_rmse(model, cols=None):
    Xs = X if cols is None else X[:, cols]
    return -cross_val_score(model, Xs, y, cv=cv, scoring="neg_root_mean_squared_error").mean()

print("CV RMSE all 12 features :", round(cv_rmse(LinearRegression()), 2))
print("CV RMSE stepwise subset :", round(cv_rmse(LinearRegression(), chosen), 2))
ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 30)))
lasso = make_pipeline(StandardScaler(), LassoCV(cv=5, random_state=0))
print("CV RMSE ridge           :", round(cv_rmse(ridge), 2))
print("CV RMSE lasso           :", round(cv_rmse(lasso), 2))
lasso.fit(X, y)
print("lasso non-zero coefs    :", int((lasso[-1].coef_ != 0).sum()), "of", X.shape[1])

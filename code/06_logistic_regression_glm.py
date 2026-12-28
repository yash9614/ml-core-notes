# Demonstrates: logistic regression as a GLM: log-odds, odds ratios, log loss and gradient descent.
# Note: notes/04-logistic-regression.md
"""Logistic regression as a GLM: log-odds, odds ratios, log loss, and the
link between statsmodels (inference) and sklearn (prediction).

Book: ch. 5 (logistic regression, generalized linear models).
"""
import inspect

import numpy as np
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

rng = np.random.default_rng(4)
n = 2000
income = rng.normal(0, 1, n)
debt_ratio = rng.normal(0, 1, n)
logit = -1.0 - 0.8 * income + 1.2 * debt_ratio
p = 1 / (1 + np.exp(-logit))
y = (rng.random(n) < p).astype(int)
X = np.column_stack([income, debt_ratio])

glm = sm.GLM(y, sm.add_constant(X), family=sm.families.Binomial()).fit()
print("GLM coefficients (true -1.0, -0.8, 1.2):", np.round(glm.params, 3))
print("odds ratios exp(beta):", np.round(np.exp(glm.params[1:]), 3))
print("95% CI debt_ratio:", np.round(glm.conf_int()[2], 3))

# No penalty. scikit-learn 1.10+ uses alpha (= 1/C, C is deprecated); older versions use C.
no_penalty = {"alpha": 0.0} if "alpha" in inspect.signature(LogisticRegression).parameters else {"C": 1e6}
sk = LogisticRegression(max_iter=1000, **no_penalty).fit(X, y)
print("sklearn (unpenalized):", np.round(np.r_[sk.intercept_, sk.coef_[0]], 3))

# Log loss by hand = negative mean log-likelihood
ph = sk.predict_proba(X)[:, 1]
ll = -np.mean(y * np.log(ph) + (1 - y) * np.log(1 - ph))
print(f"log loss by hand {ll:.4f}  sklearn {log_loss(y, ph):.4f}  GLM -llf/n {-glm.llf / n:.4f}")

# Gradient descent on log loss reaches the same answer
Xd = np.column_stack([np.ones(n), X]); w = np.zeros(3)
for _ in range(3000):
    w -= 0.5 * Xd.T @ (1 / (1 + np.exp(-Xd @ w)) - y) / n
print("gradient descent:", np.round(w, 3))

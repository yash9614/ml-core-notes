# Demonstrates: naive Bayes by hand and with sklearn, and linear vs quadratic discriminant analysis.
# Note: notes/06-naive-bayes.md and notes/15-discriminant-analysis.md
"""Naive Bayes on categorical predictors (by hand and with sklearn) and
linear discriminant analysis (LDA).

Book: ch. 5 (naive Bayes, discriminant analysis).
"""
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris, make_classification
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.model_selection import cross_val_score
from sklearn.naive_bayes import CategoricalNB
from sklearn.preprocessing import OrdinalEncoder

rng = np.random.default_rng(3)
n = 1000
purpose = rng.choice(["car", "debt", "home"], n, p=[0.3, 0.5, 0.2])
home = rng.choice(["rent", "own"], n)
p_default = 0.1 + 0.25 * (purpose == "debt") + 0.15 * (home == "rent")
y = (rng.random(n) < p_default).astype(int)
df = pd.DataFrame({"purpose": purpose, "home": home, "y": y})

# By hand: P(y|x) is proportional to P(y) * prod_j P(x_j | y)
x_new = {"purpose": "debt", "home": "rent"}
scores = {}
for c in (0, 1):
    sub = df[df.y == c]
    s = len(sub) / n
    for col, val in x_new.items():
        s *= (sub[col] == val).mean()
    scores[c] = s
p1_hand = scores[1] / (scores[0] + scores[1])

enc = OrdinalEncoder()
Xc = enc.fit_transform(df[["purpose", "home"]])
nb = CategoricalNB(alpha=1e-10).fit(Xc, y)
p1_sk = nb.predict_proba(enc.transform(pd.DataFrame([x_new])))[0, 1]
print(f"P(default | debt, rent): by hand {p1_hand:.4f}  sklearn {p1_sk:.4f}")
print(f"exact conditional rate in data:  {df[(df.purpose=='debt')&(df.home=='rent')].y.mean():.4f}")

# LDA: Fisher's direction w is proportional to S_W^-1 (mu1 - mu0)
X2, y2 = make_classification(n_samples=600, n_features=2, n_redundant=0, n_clusters_per_class=1,
                             class_sep=1.2, random_state=0)
mu0, mu1 = X2[y2 == 0].mean(0), X2[y2 == 1].mean(0)
Sw = np.cov(X2[y2 == 0].T) * (sum(y2 == 0) - 1) + np.cov(X2[y2 == 1].T) * (sum(y2 == 1) - 1)
w_hand = np.linalg.solve(Sw, mu1 - mu0)
lda = LinearDiscriminantAnalysis().fit(X2, y2)
cos = w_hand @ lda.coef_[0] / np.linalg.norm(w_hand) / np.linalg.norm(lda.coef_[0])
print(f"cosine(Fisher direction by hand, sklearn LDA coef) = {cos:.4f}")

Xi, yi = load_iris(return_X_y=True)
for m in (LinearDiscriminantAnalysis(), QuadraticDiscriminantAnalysis()):
    print(type(m).__name__, "iris 5-fold accuracy:", round(cross_val_score(m, Xi, yi, cv=5).mean(), 3))

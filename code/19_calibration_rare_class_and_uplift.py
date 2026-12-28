# Demonstrates: ROC vs PR curves, calibration, prior correction after undersampling, cost-based cutoffs and uplift.
# Note: notes/class-imbalance.md, notes/12-metrics-and-validation.md and notes/21-calibration-cost-multilabel-classical-vs-dl.md
"""Rare classes in practice: ROC vs precision-recall, probability calibration,
prior correction after undersampling, cost-based cutoffs, and a tiny uplift
(treatment effect) model.

Book: ch. 5 (evaluating classification models, strategies for imbalanced
data, uplift) and ch. 3 (A/B testing).
"""
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(0)
X, y = make_classification(30000, 10, n_informative=5, weights=[0.99], flip_y=0.002, class_sep=1.0, random_state=0)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.4, stratify=y, random_state=0)
print(f"positive rate={y.mean():.2%}")

# 1) ROC-AUC flatters rare-class problems; average precision shows the real struggle
p = LogisticRegression(max_iter=1000).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
print(f"ROC-AUC={roc_auc_score(yte, p):.3f}  PR-AUC (avg precision)={average_precision_score(yte, p):.3f}  baseline PR-AUC={yte.mean():.3f}")

# 2) Undersample the majority to 50/50, then fix the probabilities
pos = np.where(ytr == 1)[0]; neg = rng.choice(np.where(ytr == 0)[0], len(pos), replace=False)
idx = np.r_[pos, neg]
m = LogisticRegression(max_iter=1000).fit(Xtr[idx], ytr[idx])
q = m.predict_proba(Xte)[:, 1]
pi, pi_s = ytr.mean(), 0.5                                                  # true prior vs sampled prior
odds = q / (1 - q) * (pi / (1 - pi)) / (pi_s / (1 - pi_s))                  # prior correction on the odds scale
q_fixed = odds / (1 + odds)
print(f"mean p: raw undersampled={q.mean():.3f}  corrected={q_fixed.mean():.4f}  truth={yte.mean():.4f}")
print(f"Brier raw={brier_score_loss(yte, q):.4f}  corrected={brier_score_loss(yte, q_fixed):.4f}  (ranking/AUC unchanged: {roc_auc_score(yte, q):.3f} vs {roc_auc_score(yte, q_fixed):.3f})")

# 3) Calibration of a random forest (scores are not probabilities until calibrated)
rf = RandomForestClassifier(200, min_samples_leaf=3, random_state=0).fit(Xtr, ytr)
iso = CalibratedClassifierCV(RandomForestClassifier(200, min_samples_leaf=3, random_state=0), method="isotonic", cv=3).fit(Xtr, ytr)
print(f"RF Brier raw={brier_score_loss(yte, rf.predict_proba(Xte)[:, 1]):.5f}  isotonic={brier_score_loss(yte, iso.predict_proba(Xte)[:, 1]):.5f}")

# 4) Cost-based cutoff: each missed positive costs 50, each false alarm costs 1
cost = lambda t: 50 * ((p < t) & (yte == 1)).sum() + 1 * ((p >= t) & (yte == 0)).sum()
ts = np.linspace(0.005, 0.5, 100); best = ts[np.argmin([cost(t) for t in ts])]
print(f"cost at 0.5={cost(0.5)}  cost at best cutoff {best:.3f}={cost(best)}  (theory c_FP/(c_FP+c_FN)={1 / 51:.3f})")

# 5) Uplift: who responds BECAUSE of the offer? (T-learner on a simulated randomized campaign)
n = 40000
Z = rng.normal(size=(n, 3)); t = rng.integers(0, 2, n)
base = 1 / (1 + np.exp(-(-1.5 + 0.8 * Z[:, 0])))
lift = 0.25 * (Z[:, 1] > 0.5)                                               # only some customers are persuadable
yy = (rng.random(n) < np.clip(base + t * lift, 0, 1)).astype(int)
tr = np.arange(n) < n // 2; te = ~tr
m1 = RandomForestClassifier(200, min_samples_leaf=50, random_state=0).fit(Z[tr & (t == 1)], yy[tr & (t == 1)])
m0 = RandomForestClassifier(200, min_samples_leaf=50, random_state=0).fit(Z[tr & (t == 0)], yy[tr & (t == 0)])
uplift = m1.predict_proba(Z[te])[:, 1] - m0.predict_proba(Z[te])[:, 1]
top = uplift >= np.percentile(uplift, 80)
ate = lambda mask: yy[te][mask & (t[te] == 1)].mean() - yy[te][mask & (t[te] == 0)].mean()
print(f"measured effect of the offer: everyone={ate(np.ones(te.sum(), bool)):.3f}, top-20% by uplift score={ate(top):.3f}, bottom 80%={ate(~top):.3f}")

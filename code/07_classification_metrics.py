# Demonstrates: confusion matrix, precision/recall, ROC and AUC by hand, lift, and threshold choice.
# Note: notes/12-metrics-and-validation.md
"""Evaluating classifiers: confusion matrix, recall/specificity/precision,
ROC and AUC by hand, lift by decile, and threshold choice.

Book: ch. 5 (evaluating classification models).
"""
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_breast_cancer(return_X_y=True)
y = 1 - y                                             # make 1 = malignant (the "interesting" class)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.4, stratify=y, random_state=0)
p = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(Xtr, ytr).predict_proba(Xte)[:, 1]

for t in (0.5, 0.2):
    tn, fp, fn, tp = confusion_matrix(yte, p >= t).ravel()
    print(f"threshold {t}: recall={tp/(tp+fn):.3f} specificity={tn/(tn+fp):.3f} "
          f"precision={tp/(tp+fp):.3f} accuracy={(tp+tn)/len(yte):.3f}")

# ROC by sweeping thresholds; AUC by trapezoids
ths = np.r_[np.inf, np.sort(np.unique(p))[::-1]]
tpr = np.array([(p[yte == 1] >= t).mean() for t in ths])
fpr = np.array([(p[yte == 0] >= t).mean() for t in ths])
auc_trap = np.trapezoid(tpr, fpr) if hasattr(np, "trapezoid") else np.trapz(tpr, fpr)
# AUC also = P(score of random positive > score of random negative)
pos, neg = p[yte == 1], p[yte == 0]
auc_rank = ((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())
print(f"AUC trapezoid {auc_trap:.4f} | rank probability {auc_rank:.4f} | sklearn {roc_auc_score(yte, p):.4f}")

# Lift by decile: response rate in top-scored decile / overall rate
order = np.argsort(-p)
deciles = np.array_split(yte[order], 10)
base = yte.mean()
print("lift by decile:", [round(float(d.mean() / base), 2) for d in deciles])

# Cost-based threshold: a missed malignancy costs 10x a false alarm
costs = {t: 10 * ((p < t) & (yte == 1)).sum() + ((p >= t) & (yte == 0)).sum() for t in np.linspace(0.05, 0.95, 19)}
best = min(costs, key=costs.get)
print(f"cost-minimizing threshold = {best:.2f} (total cost {costs[best]})")

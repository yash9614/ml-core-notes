# Demonstrates: imbalanced data: undersampling, oversampling, class weights, SMOTE by hand, and probability shift.
# Note: notes/class-imbalance.md
"""Imbalanced data: undersampling, oversampling, class weights, a tiny
SMOTE written by hand, and why probabilities shift after rebalancing.

Book: ch. 5 (strategies for imbalanced data).
"""
import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors

X, y = make_classification(n_samples=20000, n_features=8, n_informative=4, weights=[0.98],
                           flip_y=0.01, random_state=0)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
rng = np.random.default_rng(0)
print(f"positive rate train = {ytr.mean():.3%}")


def smote(Xm, n_new, k=5):
    """Synthetic minority rows: pick a minority row, a random one of its k neighbours,
    and a random point on the segment between them."""
    nn = NearestNeighbors(n_neighbors=k + 1).fit(Xm)
    _, idx = nn.kneighbors(Xm)
    base = rng.integers(0, len(Xm), n_new)
    nb = idx[base, rng.integers(1, k + 1, n_new)]
    return Xm[base] + rng.random((n_new, 1)) * (Xm[nb] - Xm[base])


pos, neg = np.where(ytr == 1)[0], np.where(ytr == 0)[0]
sets = {"as is": (Xtr, ytr)}
keep = rng.choice(neg, len(pos), replace=False)
sets["undersample"] = (Xtr[np.r_[pos, keep]], ytr[np.r_[pos, keep]])
boot = rng.choice(pos, len(neg), replace=True)
sets["oversample (bootstrap)"] = (Xtr[np.r_[neg, boot]], ytr[np.r_[neg, boot]])
syn = smote(Xtr[pos], len(neg) - len(pos))
sets["SMOTE (hand)"] = (np.r_[Xtr, syn], np.r_[ytr, np.ones(len(syn), int)])

for name, (Xs, ys) in sets.items():
    m = LogisticRegression(max_iter=1000).fit(Xs, ys)
    p = m.predict_proba(Xte)[:, 1]
    print(f"{name:24s} AUC={roc_auc_score(yte, p):.3f} PR-AUC={average_precision_score(yte, p):.3f} "
          f"recall@0.5={recall_score(yte, p >= 0.5):.3f} mean p={p.mean():.3f}")
m = LogisticRegression(max_iter=1000, class_weight="balanced").fit(Xtr, ytr)
p = m.predict_proba(Xte)[:, 1]
print(f"{'class_weight=balanced':24s} AUC={roc_auc_score(yte, p):.3f} PR-AUC={average_precision_score(yte, p):.3f} "
      f"recall@0.5={recall_score(yte, p >= 0.5):.3f} mean p={p.mean():.3f}")
print("Note: rebalancing mainly shifts where the 0.5 cut falls (recall jumps) and inflates the mean"
      " predicted probability to about 0.43 while the true rate is about 2.4%. Ranking metrics move"
      " far less. Recalibrate before reading p as a probability, and compare on PR-AUC, not accuracy.")

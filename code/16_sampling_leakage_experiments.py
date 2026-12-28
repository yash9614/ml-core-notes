# Demonstrates: sampling bias, leakage, the bootstrap, confidence intervals and A/B tests.
# Note: docs/book_notes/practical_statistics_for_data_scientists/02-sampling-leakage-and-experiments.md
"""Sampling, leakage, the bootstrap and experiments.

Book: ch. 2 (random sampling, selection bias, sampling distribution, CLT,
bootstrap, confidence intervals) and ch. 3 (A/B tests, permutation tests,
multiple testing, power and sample size, multi-arm bandits).
"""
import numpy as np
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(0)

# 1) LEAKAGE: select features on all rows, then cross-validate -> fake skill on pure noise
X = rng.normal(size=(100, 2000)); y = rng.integers(0, 2, 100)
Xsel = SelectKBest(f_classif, k=20).fit_transform(X, y)                       # leak: uses y from every fold
leaky = cross_val_score(LogisticRegression(max_iter=500), Xsel, y, cv=5).mean()
honest = cross_val_score(make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression(max_iter=500)), X, y, cv=5).mean()
print(f"noise data: leaky CV accuracy={leaky:.2f} vs pipeline CV accuracy={honest:.2f} (truth is 0.50)")

# 2) GROUP leakage: rows from the same customer in both train and validation
n_cust, per = 80, 10
cust = np.repeat(np.arange(n_cust), per)
cust_effect = rng.normal(size=(n_cust, 5))[cust]
Xg = cust_effect + rng.normal(0, 0.3, (n_cust * per, 5))
yg = np.repeat(rng.integers(0, 2, n_cust), per)                                # label is constant per customer, unrelated to X
rf = RandomForestClassifier(100, random_state=0)
print(f"random KFold  accuracy={cross_val_score(rf, Xg, yg, cv=KFold(5, shuffle=True, random_state=0)).mean():.2f}"
      f"  GroupKFold accuracy={cross_val_score(rf, Xg, yg, cv=GroupKFold(5), groups=cust).mean():.2f}")

# 3) SELECTION BIAS: fit on only the high earners, apply to everyone
xs = rng.normal(size=5000); ys = 2 * xs + rng.normal(0, 2, 5000)
keep = ys > 1
slope_all = np.polyfit(xs, ys, 1)[0]; slope_sel = np.polyfit(xs[keep], ys[keep], 1)[0]
print(f"slope on all rows={slope_all:.2f}; on rows selected by outcome={slope_sel:.2f} (attenuated)")

# 4) SAMPLING DISTRIBUTION: SE shrinks as 1/sqrt(n); CLT makes means near-normal even for skewed data
pop = rng.exponential(10, 200_000)
for n in (5, 30, 300):
    means = np.array([rng.choice(pop, n).mean() for _ in range(2000)])
    print(f"n={n:3d} SE empirical={means.std():.2f} formula s/sqrt(n)={pop.std() / np.sqrt(n):.2f} skew of means={stats.skew(means):.2f}")

# 5) BOOTSTRAP CI for a median (no formula exists), and for a model metric
sample = rng.lognormal(3, 0.8, 200)
boot = np.array([np.median(rng.choice(sample, 200)) for _ in range(5000)])
print(f"median={np.median(sample):.1f} bootstrap 95% CI={np.round(np.percentile(boot, [2.5, 97.5]), 1)}")

# 6) A/B TEST: two-proportion z-test vs permutation test
a_n, a_x, b_n, b_x = 5000, 260, 5000, 310
p_pool = (a_x + b_x) / (a_n + b_n)
z = (b_x / b_n - a_x / a_n) / np.sqrt(p_pool * (1 - p_pool) * (1 / a_n + 1 / b_n))
print(f"z={z:.2f} two-sided p={2 * stats.norm.sf(abs(z)):.4f}")
pool = np.r_[np.ones(a_x + b_x), np.zeros(a_n + b_n - a_x - b_x)]
diffs = []
for _ in range(5000):
    rng.shuffle(pool); diffs.append(pool[:b_n].mean() - pool[b_n:].mean())
print(f"permutation p={(np.abs(diffs) >= abs(b_x / b_n - a_x / a_n)).mean():.4f}")

# 7) MULTIPLE TESTING: 100 useless features at alpha=0.05
pvals = np.array([stats.ttest_ind(rng.normal(size=50), rng.normal(size=50)).pvalue for _ in range(100)])
bh_order = np.argsort(pvals); m = len(pvals)
bh_reject = (pvals[bh_order] <= 0.05 * np.arange(1, m + 1) / m)
print(f"false positives: raw={int((pvals < .05).sum())}, Bonferroni={int((pvals < .05 / m).sum())}, "
      f"Benjamini-Hochberg={int(bh_reject.sum())}")

# 8) POWER / SAMPLE SIZE for detecting 5.0% -> 6.0% conversion
def n_per_arm(p1, p2, alpha=0.05, power=0.8):
    za, zb = stats.norm.isf(alpha / 2), stats.norm.isf(1 - power)
    return int(np.ceil((za + zb) ** 2 * (p1 * (1 - p1) + p2 * (1 - p2)) / (p1 - p2) ** 2))
print("n per arm for 5% -> 6%:", n_per_arm(.05, .06), "| for 5% -> 5.5%:", n_per_arm(.05, .055))

# 9) MULTI-ARM BANDIT: Thompson sampling vs fixed 3-way split
true_p = np.array([.04, .05, .07]); T = 6000
alpha_, beta_ = np.ones(3), np.ones(3); reward_ts = 0
for _ in range(T):
    arm = np.argmax(rng.beta(alpha_, beta_)); r = rng.random() < true_p[arm]
    alpha_[arm] += r; beta_[arm] += 1 - r; reward_ts += r
reward_even = (rng.random((T, 3)) < true_p).mean(0).mean() * T
print(f"conversions: Thompson={int(reward_ts)} vs even split~{reward_even:.0f}; pulls per arm={(alpha_ + beta_ - 2).astype(int)}")

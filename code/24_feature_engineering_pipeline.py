# Demonstrates: a leakage-free ColumnTransformer + Pipeline on mixed numeric, categorical and text features, missing indicators, and out-of-fold vs naive target encoding.
# Note: companion to notes/feature-engineering.md (also supports notes/practical-workflow.md and notes/20-time-series-basics-for-ml.md).
"""Feature engineering without leakage.

Sections
  1. Mixed-type Pipeline: numeric (median impute + missing indicator + scale),
     categorical (most-frequent impute + one-hot) and text (TF-IDF), all fitted
     on the training split only.
  2. Naive target encoding (uses each row's own label) vs out-of-fold target
     encoding with smoothing, compared on cross-validated AUC.
  3. TimeSeriesSplit: every validation fold lies strictly after its training fold.

Synthetic data, runs offline.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, TimeSeriesSplit, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RNG = np.random.default_rng(42)


def make_mixed_frame(n=600):
    age = RNG.normal(40, 12, n)
    income = RNG.lognormal(10.5, 0.5, n)
    city = RNG.choice(["delhi", "mumbai", "pune", "chennai"], n, p=[0.4, 0.3, 0.2, 0.1])
    plan = RNG.choice(["basic", "plus", "pro"], n)
    words_pos = ["great", "love", "fast", "helpful", "smooth"]
    words_neg = ["bad", "slow", "broken", "late", "refund"]
    neutral = ["order", "item", "delivery", "app", "today"]
    logit = -1.0 + 0.04 * (age - 40) + 0.6 * (plan == "pro") - 0.5 * (city == "chennai")
    y = (RNG.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    texts = []
    for label in y:
        # 15% of reviews use the opposite sentiment's words, so text is informative but not perfect
        flip = RNG.random() < 0.15
        pool = words_pos if (label == 1) != flip else words_neg
        toks = list(RNG.choice(neutral, 2)) + list(RNG.choice(pool, 2))
        texts.append(" ".join(toks))
    df = pd.DataFrame({"age": age, "income": income, "city": city, "plan": plan, "review": texts})
    # Missingness that depends on income (MAR-like): high incomes skip more often.
    miss = RNG.random(n) < 0.05 + 0.25 * (income > np.median(income))
    df.loc[miss, "income"] = np.nan
    df.loc[RNG.random(n) < 0.03, "city"] = np.nan
    return df, y


def build_pipeline():
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    pre = ColumnTransformer([
        ("num", numeric, ["age", "income"]),
        ("cat", categorical, ["city", "plan"]),
        ("txt", TfidfVectorizer(min_df=2), "review"),
    ])
    return Pipeline([("pre", pre), ("model", LogisticRegression(max_iter=1000))])


def naive_target_encode(cat, y, smoothing=10.0):
    """Leaky: each row's encoding uses its own target."""
    prior = y.mean()
    stats = pd.DataFrame({"c": cat, "y": y}).groupby("c")["y"].agg(["mean", "count"])
    smooth = (stats["mean"] * stats["count"] + prior * smoothing) / (stats["count"] + smoothing)
    return cat.map(smooth).to_numpy(), smooth, prior


def fit_target_map(cat, y, smoothing=10.0):
    prior = float(np.mean(y))
    stats = pd.DataFrame({"c": np.asarray(cat), "y": np.asarray(y)}).groupby("c")["y"].agg(["mean", "count"])
    smooth = (stats["mean"] * stats["count"] + prior * smoothing) / (stats["count"] + smoothing)
    return smooth, prior


def oof_target_encode(cat, y, n_splits=5, smoothing=10.0, seed=0):
    """Out-of-fold encoding: a row is encoded from the other folds only."""
    cat = pd.Series(np.asarray(cat))
    y = np.asarray(y, dtype=float)
    enc = np.empty(len(cat))
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, va in kf.split(cat):
        smooth, prior = fit_target_map(cat.iloc[tr], y[tr], smoothing)
        enc[va] = cat.iloc[va].map(smooth).fillna(prior).to_numpy()
    full_map, prior = fit_target_map(cat, y, smoothing)
    return enc, full_map, prior


def main():
    print("=" * 72)
    print("1. Mixed numeric + categorical + text pipeline")
    print("=" * 72)
    df, y = make_mixed_frame()
    X_train, X_test, y_train, y_test = train_test_split(df, y, test_size=0.25, random_state=0, stratify=y)
    pipe = build_pipeline()
    pipe.fit(X_train, y_train)  # imputers, scaler, encoder and TF-IDF vocabulary see training rows only
    auc = roc_auc_score(y_test, pipe.predict_proba(X_test)[:, 1])
    names = pipe.named_steps["pre"].get_feature_names_out()
    indicators = [n for n in names if "missingindicator" in n]
    print(f"train rows {len(X_train)}, test rows {len(X_test)}")
    print(f"missing income: train {X_train['income'].isna().mean():.3f}, test {X_test['income'].isna().mean():.3f}")
    print(f"transformed feature count: {len(names)}")
    print(f"missing-indicator columns: {indicators}")
    print(f"test ROC-AUC: {auc:.3f}")
    assert indicators, "add_indicator=True should add a missingness column"
    assert auc > 0.65
    # Unseen category at inference must not crash.
    unseen = X_test.head(3).copy()
    unseen["city"] = "kolkata"
    pipe.predict_proba(unseen)
    print("unseen category 'kolkata' handled by handle_unknown='ignore'")

    print()
    print("=" * 72)
    print("2. Target encoding: naive (leaky) vs out-of-fold")
    print("=" * 72)
    n = 400
    # High-cardinality ID with NO real signal: 200 levels, random labels.
    ids = pd.Series(RNG.integers(0, 200, n).astype(str))
    y_noise = RNG.integers(0, 2, n)
    leaky, _, _ = naive_target_encode(ids, y_noise)
    oof, _, _ = oof_target_encode(ids, y_noise)
    auc_leaky = roc_auc_score(y_noise, leaky)
    auc_oof = roc_auc_score(y_noise, oof)
    print(f"noise-only high-cardinality feature, in-sample AUC of the encoding itself:")
    print(f"  naive target encoding:        {auc_leaky:.3f}  (looks predictive, pure leakage)")
    print(f"  out-of-fold target encoding:  {auc_oof:.3f}  (near 0.5, correctly shows no signal)")
    assert auc_leaky > 0.75
    assert abs(auc_oof - 0.5) < 0.12

    # Honest evaluation: encode inside each CV fold using training rows only.
    kf = KFold(n_splits=5, shuffle=True, random_state=1)
    scores_naive, scores_oof = [], []
    ids_arr = ids.to_numpy()
    for tr, va in kf.split(ids_arr):
        # "naive" here still leaks within the training fold, but the validation rows
        # are encoded from the training fold, so the CV score is not inflated by
        # validation labels. The leak shows up as overfitting to rare levels.
        m_tr, prior = fit_target_map(ids_arr[tr], y_noise[tr])
        xtr = pd.Series(ids_arr[tr]).map(m_tr).fillna(prior).to_numpy()
        xva = pd.Series(ids_arr[va]).map(m_tr).fillna(prior).to_numpy()
        clf = LogisticRegression().fit(xtr[:, None], y_noise[tr])
        scores_naive.append(roc_auc_score(y_noise[va], clf.predict_proba(xva[:, None])[:, 1]))
        enc_tr, _, _ = oof_target_encode(ids_arr[tr], y_noise[tr], seed=2)
        clf2 = LogisticRegression().fit(enc_tr[:, None], y_noise[tr])
        scores_oof.append(roc_auc_score(y_noise[va], clf2.predict_proba(xva[:, None])[:, 1]))
    print(f"  CV AUC, encoding fitted on the training fold:      {np.mean(scores_naive):.3f}")
    print(f"  CV AUC, out-of-fold encoding inside training fold: {np.mean(scores_oof):.3f}")

    print()
    print("=" * 72)
    print("3. TimeSeriesSplit keeps validation after training")
    print("=" * 72)
    tscv = TimeSeriesSplit(n_splits=4)
    idx = np.arange(20)
    for k, (tr, va) in enumerate(tscv.split(idx), start=1):
        print(f"  fold {k}: train {tr[0]}..{tr[-1]} ({len(tr)} rows), valid {va[0]}..{va[-1]} ({len(va)} rows)")
        assert tr.max() < va.min(), "validation must be strictly later than training"
    print("every validation fold starts after the end of its training fold")

    print("\nAll feature-engineering checks passed.")


if __name__ == "__main__":
    main()

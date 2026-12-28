# Feature engineering for tabular machine learning

How to build features that help a model without leaking information from the target or the test set. This note goes beyond the shorter [codebasics feature-engineering takeaways](codebasics/feature-engineering.md), which focus on feature creation and selection with correlation and VIF.

**Run it:** [`code/24_feature_engineering_pipeline.py`](../code/24_feature_engineering_pipeline.py) builds the mixed-type pipeline below, compares naive and out-of-fold target encoding, and shows `TimeSeriesSplit` folds.

## Contents

- [1. Target encoding, frequency encoding, and their leakage risks](#1-target-encoding-frequency-encoding-and-their-leakage-risks)
- [2. Interaction terms and polynomial features](#2-interaction-terms-and-polynomial-features)
- [3. Missing-value indicators](#3-missing-value-indicators)
- [4. Mixed types with ColumnTransformer and Pipeline](#4-mixed-types-with-columntransformer-and-pipeline)
- [5. Embeddings vs one-hot vs ordinal encoding](#5-embeddings-vs-one-hot-vs-ordinal-encoding)
- [Common pitfalls](#common-pitfalls)
- [Interview questions](#interview-questions)

## 1. Target encoding, frequency encoding, and their leakage risks

**Target encoding** (mean encoding) replaces each category with the average target for that category. It turns a high-cardinality column such as postcode or product ID into one numeric column, which one-hot encoding would explode into thousands.

The naive version computes the mean on all rows, including the row being encoded:

$$
\text{enc}(c) = \frac{1}{n_c}\sum_{i:\,x_i = c} y_i
$$

**Leakage risk.** Each row's own label is part of its feature. A category that appears once is encoded as exactly its own label, so the model can "read" the target. Training scores look excellent and validation scores collapse. In [`code/24`](../code/24_feature_engineering_pipeline.py), a random ID column with 200 levels and random labels gets an in-sample AUC of about 0.84 from naive target encoding, even though it carries no signal.

**Fixes.**

- **Out-of-fold encoding:** split the training data into $K$ folds; encode each fold using category means computed from the other $K-1$ folds only. The same noise-only column then scores about 0.45–0.5.
- **Smoothing:** pull rare categories toward the global mean $\bar y$:

$$
\text{enc}(c) = \frac{n_c\,\bar y_c + m\,\bar y}{n_c + m}
$$

  where $m$ is the smoothing strength. Large $n_c$ keeps the category mean; small $n_c$ shrinks toward the prior.
- **Unseen categories** at validation or serving time get the prior $\bar y$.
- **Inside cross-validation:** when evaluating, the encoding must be learned from each training fold only. scikit-learn's `TargetEncoder` does cross-fitted encoding internally during `fit_transform` and uses the full-fit mapping in `transform`.
- **Time-ordered data:** encode each row using only earlier rows (expanding mean), never future labels.

**Frequency (count) encoding** replaces a category with how often it appears, or its proportion. It does not use the target, so it cannot leak labels, but the counts should still be computed on training data only so the test distribution does not influence the mapping. It helps when frequency itself is informative (popular vs rare products) and is a safe baseline for high-cardinality columns.

| Encoding | Uses target? | Leakage risk | Good for |
|---|---|---|---|
| One-hot | no | none (fit categories on train) | low-cardinality nominal features |
| Ordinal | no | none | ordered categories; trees |
| Frequency | no | low (fit counts on train) | high cardinality when frequency matters |
| Target, naive | yes | high | never as computed on all rows |
| Target, out-of-fold + smoothing | yes, carefully | low if done inside folds | high cardinality with tree or linear models |

## 2. Interaction terms and polynomial features

An **interaction** $x_1 x_2$ lets the effect of one feature depend on another (for example, discount × loyalty member). A **polynomial feature** $x^2, x^3$ lets a linear model fit curvature.

- **Linear and logistic models** cannot represent interactions or curves unless you add them explicitly. Adding a few domain-motivated interactions often helps more than raising the polynomial degree.
- **Trees and boosted trees** split on one feature at a time but combine features along a path, so they capture interactions automatically. Explicit interactions rarely help them and add noise.
- **Overfitting risk:** `PolynomialFeatures(degree=d)` on $p$ features creates $\binom{p+d}{d}$ columns, which grows quickly. High degrees oscillate and extrapolate badly. Use cross-validation to choose the degree, keep degrees low (2–3), and pair polynomials with ridge or lasso.
- **Scaling:** polynomial terms have very different magnitudes ($x^2$ vs $x$), so scale after expanding when the model is regularised or distance-based.
- **Splines** are usually better than high-degree polynomials for smooth curves; see [regularisation](03-regularization.md#from-the-book-practical-statistics-for-data-scientists-ch-4-and-6).

## 3. Missing-value indicators

A missing value can itself be informative. `SimpleImputer(strategy="median", add_indicator=True)` fills missing values and adds a binary column that is 1 where the original value was missing.

Why the mechanism matters:

- **MCAR** (missing completely at random): missingness unrelated to any data. The indicator adds little; simple imputation is fine.
- **MAR** (missing at random): missingness depends on other observed columns, for example income missing more often for certain age groups. Impute using other features; the indicator can still help.
- **MNAR** (missing not at random): missingness depends on the missing value itself, for example high earners skipping an income question. Imputed values are biased, and the indicator carries signal the imputed value lost.

Rules:

- Fit the imputer and decide indicator columns on training data only.
- Indicators for columns with no missing values in training will not be created; at inference, unseen missingness is then imputed without a flag. Check missingness patterns in production.
- Tree libraries that handle missing values natively (XGBoost, LightGBM, HistGradientBoosting) can learn a default direction for missing values; an indicator is still useful when missingness is MNAR.
- See [advanced Q&A M1–M3](../interview/ml_interview_qa_advanced.md#data-preparation-and-leakage).

## 4. Mixed types with ColumnTransformer and Pipeline

Real tables mix numeric, categorical and text columns. `ColumnTransformer` applies a different preprocessing pipeline to each group and concatenates the results; wrapping it with the model in a `Pipeline` guarantees that every fitted statistic comes from training rows only, including inside cross-validation.

```python
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

numeric = Pipeline([
    ("impute", SimpleImputer(strategy="median", add_indicator=True)),
    ("scale", StandardScaler()),
])
categorical = Pipeline([
    ("impute", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])
preprocess = ColumnTransformer([
    ("num", numeric, ["age", "income"]),
    ("cat", categorical, ["city", "plan"]),
    ("txt", TfidfVectorizer(min_df=2), "review"),
])
model = Pipeline([("pre", preprocess), ("clf", LogisticRegression(max_iter=1000))])

model.fit(X_train, y_train)          # imputers, scaler, categories and vocabulary learned on train only
model.predict_proba(X_test)          # test rows are only transformed
```

Notes:

- `TfidfVectorizer` expects a 1-D text column, so pass the column name as a string, not a list.
- `handle_unknown="ignore"` lets unseen categories at inference become all-zero instead of raising an error.
- `Pipeline` works with `GridSearchCV`, so hyperparameters such as `clf__C` are tuned without leakage.
- For time-ordered data, pass `TimeSeriesSplit` as the CV splitter so validation folds always come after training folds.

## 5. Embeddings vs one-hot vs ordinal encoding

| Method | Output | Use when | Watch out |
|---|---|---|---|
| One-hot | one binary column per category | few categories (roughly < 15–20), linear models, interpretability | high cardinality makes wide, sparse matrices |
| Ordinal | one integer per category | categories have a true order (small < medium < large); tree models | implies an order; wrong for nominal data in linear or distance models |
| Frequency / target | one number per category | high cardinality | target encoding leakage (section 1) |
| Embeddings | short dense learned vector per category | very high cardinality (users, products, postcodes), neural networks, recommenders | needs enough data per category; extra training complexity; less interpretable |

Rule of thumb: start with one-hot for low cardinality and target or frequency encoding for high cardinality in classical models. Use learned embeddings when a neural model is justified and categories are numerous, or reuse pretrained text embeddings as features for classical models.

## Common pitfalls

- Fitting encoders, imputers, scalers or target encodings before the split.
- Target encoding without out-of-fold computation or smoothing.
- Label-encoding nominal categories for linear, KNN or SVM models, which invents an order.
- Creating features from future information (full-history aggregates, centred rolling windows).
- Selecting features with the target on the full dataset before cross-validation.
- Dropping missing-value indicators when missingness is informative.

## Interview questions

1. What is target encoding, and how can it leak the target? How do out-of-fold encoding and smoothing prevent it?
2. When would you use frequency encoding instead of target encoding?
3. Why do interaction terms help linear models more than tree models?
4. What does `add_indicator=True` do, and when is a missing indicator useful?
5. How do MCAR, MAR and MNAR change your imputation choice?
6. How do you preprocess numeric, categorical and text columns together without leakage?
7. When are embeddings preferable to one-hot encoding?
8. Why is ordinal encoding risky for nominal categories in linear models?

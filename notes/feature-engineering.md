# Feature engineering for tabular machine learning

How to build features that help a model without leaking information from the target or the test set. This note goes beyond the shorter [codebasics feature-engineering takeaways](codebasics/feature-engineering.md), which focus on feature creation and selection with correlation and VIF.

**Run it:** [`code/24_feature_engineering_pipeline.py`](../code/24_feature_engineering_pipeline.py) builds the mixed-type pipeline below, compares naive and out-of-fold target encoding, and shows `TimeSeriesSplit` folds.

## Contents

- [1. Target encoding, frequency encoding, and their leakage risks](#1-target-encoding-frequency-encoding-and-their-leakage-risks)
  - [Worked example: smoothing a rare and a common category](#worked-example-smoothing-a-rare-and-a-common-category)
  - [Out-of-fold encoding vs naive encoding](#out-of-fold-encoding-vs-naive-encoding)
  - [High-cardinality pitfalls](#high-cardinality-pitfalls)
  - [Frequency encoding and rare-category grouping](#frequency-encoding-and-rare-category-grouping)
- [2. Interaction terms and polynomial features](#2-interaction-terms-and-polynomial-features)
- [3. Missing-value indicators](#3-missing-value-indicators)
- [4. Mixed types with ColumnTransformer and Pipeline](#4-mixed-types-with-columntransformer-and-pipeline)
  - [Leakage-free pipeline diagram](#leakage-free-pipeline-diagram)
  - [Datetime and cyclical features](#datetime-and-cyclical-features)
- [5. Embeddings vs one-hot vs ordinal encoding](#5-embeddings-vs-one-hot-vs-ordinal-encoding)
- [6. Encoding decision matrix](#6-encoding-decision-matrix)
- [7. Feature scaling and monotonic transforms](#7-feature-scaling-and-monotonic-transforms)
- [Common pitfalls](#common-pitfalls)
- [Interview questions](#interview-questions)
- [Answered interview questions](#answered-interview-questions)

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
\hat y_c = \frac{n_c\,\bar y_c + m\,\bar y}{n_c + m}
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

### Worked example: smoothing a rare and a common category

Binary target (for example, clicked or not). Global mean $\bar y = 0.20$, smoothing $m = 10$.

| Category | Rows $n_c$ | Category mean $\bar y_c$ | Smoothed $\hat y_c = \dfrac{n_c \bar y_c + m \bar y}{n_c + m}$ | Result |
|---|---|---|---|---|
| Common city | 200 | 0.35 | $\dfrac{200 \times 0.35 + 10 \times 0.20}{210} = \dfrac{72}{210}$ | 0.343 (almost unchanged) |
| Rare postcode | 2 | 1.00 | $\dfrac{2 \times 1.00 + 10 \times 0.20}{12} = \dfrac{4}{12}$ | 0.333 (pulled toward 0.20) |
| Seen once, positive | 1 | 1.00 | $\dfrac{1 \times 1.00 + 10 \times 0.20}{11} = \dfrac{3}{11}$ | 0.273 (close to the prior) |

Without smoothing, the rare postcode would be encoded as 1.00, and if the encoding is naive, both of its rows carry their own label. Smoothing makes rare categories look like the average until there is enough evidence. Choose $m$ by cross-validation; larger $m$ means stronger shrinkage.

### Out-of-fold encoding vs naive encoding

| Step | Naive (leaky) | Out-of-fold (safe) |
|---|---|---|
| Compute category means | on all training rows, including the row itself | for each fold, on the other folds only |
| Encode training rows | with means that include their own label | with means that exclude their fold |
| Encode validation/test rows | with the full training mapping | with the full training mapping (validation labels never used) |
| Symptom if wrong | training score high, validation score much lower | training and validation scores consistent |

A practical pattern: during training, use out-of-fold encodings so the model does not see its own labels; at inference, use the mapping fitted on all training rows (with smoothing). `sklearn.preprocessing.TargetEncoder` implements this cross-fitting.

### High-cardinality pitfalls

- **Rare levels dominate leakage.** The fewer rows a category has, the more its naive encoding reflects those rows' own labels.
- **New categories at serving time.** Categories unseen in training need a defined fallback (the prior for target encoding, 0 for frequency or one-hot with `handle_unknown="ignore"`).
- **Category drift.** Product catalogues and postcodes change; monitor the share of unseen categories in production.
- **Target encoding for regression** uses category means of a continuous target; the same leakage rules apply. For multiclass targets, encode with the rate of each class.
- **Combining with one-hot.** For mixed cardinality, one-hot the common levels and target-encode or group the rare ones.

### Frequency encoding and rare-category grouping

- **Frequency encoding:** `counts = X_train[col].value_counts()` then `X[col].map(counts).fillna(0)`. Useful when popularity matters, and safe because it ignores the target.
- **Rare-category grouping:** merge infrequent levels into an "other" bucket before one-hot encoding. `OneHotEncoder(min_frequency=...)` groups categories below a count or fraction, and `OneHotEncoder(max_categories=...)` keeps only the most frequent categories and groups the rest. Both reduce width and overfitting to rare levels.
- Fit these on training data only; categories that are rare in training but common later still map to "other" or unknown.

## 2. Interaction terms and polynomial features

An **interaction** $x_1 x_2$ lets the effect of one feature depend on another (for example, discount × loyalty member). A **polynomial feature** $x^2, x^3$ lets a linear model fit curvature.

- **Linear and logistic models** cannot represent interactions or curves unless you add them explicitly. Adding a few domain-motivated interactions often helps more than raising the polynomial degree.
- **Trees and boosted trees** split on one feature at a time but combine features along a path, so they capture interactions automatically. Explicit interactions rarely help them and add noise.
- **Overfitting risk:** `PolynomialFeatures(degree=d)` on $p$ features creates $\binom{p+d}{d}$ columns, which grows quickly. High degrees oscillate and extrapolate badly. Use cross-validation to choose the degree, keep degrees low (2–3), and pair polynomials with ridge or lasso.
- **Scaling:** polynomial terms have very different magnitudes ($x^2$ vs $x$), so scale after expanding when the model is regularised or distance-based.
- **Splines** are usually better than high-degree polynomials for smooth curves; see [regularisation](03-regularization.md#from-the-book-practical-statistics-for-data-scientists-ch-4-and-6).

**Worked intuition.** Suppose spend depends on price, but the price effect is smaller for loyalty members.

- A linear model with `price` and `member` alone fits one price slope for everyone.
- Adding `price × member` lets the slope differ by membership: $\hat y = b_0 + b_1\,\text{price} + b_2\,\text{member} + b_3\,(\text{price} \times \text{member})$. For non-members the price slope is $b_1$; for members it is $b_1 + b_3$.
- A tree can find the same pattern by splitting on `member` and then on `price` inside each branch, so the explicit product adds little.

**Why polynomial features inflate variance and VIF.** Powers of the same feature are strongly correlated: for a positive feature, $x$ and $x^2$ move together. Correlated columns make OLS coefficients unstable and raise their variance inflation factors, so small data changes swing the coefficients. Centering or standardising $x$ before expanding reduces (but does not remove) this correlation. Ridge or lasso stabilises the fit by shrinking the extra coefficients; choose the degree and penalty together by cross-validation.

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

**Native missing handling vs imputation.**

| Model family | Missing values | Typical approach |
|---|---|---|
| Linear / logistic regression, SVM, KNN | not accepted by standard implementations | impute (median, model-based) inside the pipeline, plus indicators when missingness is informative |
| Random forest / gradient boosting in scikit-learn | `HistGradientBoosting` handles missing natively; plain forests generally need imputation | native handling or impute |
| XGBoost, LightGBM, CatBoost | learn which branch missing values follow | can leave missing; add indicators if missingness itself is meaningful |

Imputation changes distributions: mean imputation shrinks variance and weakens correlations, so prefer median for skewed features and model-based imputation when relationships matter. Whatever you choose, fit it on training folds only.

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

### Leakage-free pipeline diagram

```mermaid
flowchart TD
    RAW["Raw table: numeric, categorical, text, datetime"] --> SPLIT{"Split first: train / validation / test, respecting time and groups"}
    SPLIT --> TR["Training rows"]
    SPLIT --> HO["Validation and test rows"]
    TR --> CT["ColumnTransformer fitted on training rows only"]
    CT --> NUM["Numeric: impute with indicator, transform, scale"]
    CT --> CAT["Categorical: impute, one-hot or out-of-fold target encoding"]
    CT --> TXT["Text: TF-IDF vocabulary and IDF from training rows"]
    CT --> DT["Datetime: calendar parts, sin/cos cycles, past-only lags"]
    NUM --> MODEL["Model fitted on transformed training rows"]
    CAT --> MODEL
    TXT --> MODEL
    DT --> MODEL
    HO --> APPLY["Transform with the fitted pipeline, no refitting"]
    MODEL --> APPLY
    APPLY --> EVAL["Evaluate: validation for choices, test once"]
    LEAK["Leakage paths: fit before split, target encoding with own label, future lags"] -.-> CT
```

### Datetime and cyclical features

Datetime columns carry calendar structure that raw timestamps hide.

- **Calendar parts:** hour, day of week, month, weekend or holiday flags, days since an event.
- **Cyclical encoding:** hour 23 and hour 0 are adjacent, but as numbers they are far apart. Map a cycle of period $T$ to a point on a circle:

$$
x_{\sin} = \sin\!\left(\frac{2\pi t}{T}\right), \qquad x_{\cos} = \cos\!\left(\frac{2\pi t}{T}\right)
$$

  with $T = 24$ for hour of day and $T = 7$ for day of week. Use both components; either one alone maps two different times to the same value. This matters most for linear and distance-based models; trees can split on the raw hour but still benefit near cycle boundaries.
- **Lag and rolling features:** previous values (`lag_1`, `lag_7`) and rolling statistics (`rolling_mean_7`). Compute them only from data available **before** the prediction time: shift before rolling (`s.shift(1).rolling(7).mean()`), never use centred windows, and never aggregate over the full history including the future.
- **Validation:** use time-ordered splits such as `TimeSeriesSplit`; see [time series basics](20-time-series-basics-for-ml.md#validation-the-most-important-part).

## 5. Embeddings vs one-hot vs ordinal encoding

| Method | Output | Use when | Watch out |
|---|---|---|---|
| One-hot | one binary column per category | few categories (roughly < 15–20), linear models, interpretability | high cardinality makes wide, sparse matrices |
| Ordinal | one integer per category | categories have a true order (small < medium < large); tree models | implies an order; wrong for nominal data in linear or distance models |
| Frequency / target | one number per category | high cardinality | target encoding leakage (section 1) |
| Embeddings | short dense learned vector per category | very high cardinality (users, products, postcodes), neural networks, recommenders | needs enough data per category; extra training complexity; less interpretable |

Rule of thumb: start with one-hot for low cardinality and target or frequency encoding for high cardinality in classical models. Use learned embeddings when a neural model is justified and categories are numerous, or reuse pretrained text embeddings as features for classical models.

## 6. Encoding decision matrix

| Encoding | Output size | Uses target | Leakage risk | Best for | Weak spots | Model sensitivity |
|---|---|---|---|---|---|---|
| One-hot | one column per level | no | none if fitted on train | low-cardinality nominal features | wide sparse matrices at high cardinality | good for linear models, KNN, SVM; fine for trees |
| Ordinal | one column | no | none | ordered categories; tree models | invents order for nominal levels | risky for linear, KNN, SVM on nominal data; fine for trees |
| Target (out-of-fold + smoothing) | one column | yes | high if naive | high cardinality | rare levels, unseen levels, drift | useful for trees and linear models |
| Frequency / count | one column | no | low | high cardinality when popularity matters | different categories with the same count collide | simple baseline for any model |
| Hashing | fixed number of columns | no | none | very high cardinality, streaming data | hash collisions mix categories | works with linear models on sparse inputs |
| Learned embeddings | small dense vector per level | yes (trained with the model) | low if trained on train only | very high cardinality with neural models or recommenders | needs data and tuning; less interpretable | neural networks |

## 7. Feature scaling and monotonic transforms

**Scaling** changes units; **monotonic transforms** change shape while preserving order.

| Method | What it does | Use when |
|---|---|---|
| StandardScaler | zero mean, unit variance | linear/logistic regression with penalties, SVM, PCA, neural nets |
| MinMaxScaler | scales to a fixed range, usually [0, 1] | bounded inputs, some neural nets; sensitive to outliers |
| RobustScaler | centres by median and scales by IQR | features with outliers |
| log1p | $\log(1 + x)$ for non-negative skewed features | prices, counts, incomes |
| Box-Cox | power transform for strictly positive data | skewed positive features |
| Yeo-Johnson | power transform that also handles zero and negative values | skewed features with zeros or negatives |

Which models care:

- **Care about scale:** KNN, SVM, K-means, PCA, penalised linear and logistic regression, gradient-descent training, neural networks.
- **Mostly indifferent:** decision trees, random forests and boosted trees, because they split one feature at a time by thresholds. Monotonic transforms do not change tree splits on that feature.
- **Shape matters for linear models:** log or power transforms can make skewed relationships more linear and residuals better behaved.

Always fit scalers and transform parameters on training data only.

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

## Answered interview questions

**Q1. Explain target encoding leakage with a quick numerical example, and how smoothing helps.**

<details><summary>Answer</summary>

Naive target encoding replaces a category with the mean target of its rows, including the row being encoded. If a postcode appears twice and both rows are positive, it is encoded as 1.0, so the feature repeats the label. With global mean 0.20 and $m = 10$, smoothing gives $\hat y_c = \frac{2 \times 1.0 + 10 \times 0.2}{12} = 0.333$, close to the prior. Out-of-fold encoding additionally computes each row's encoding without its own fold, so training rows cannot read their own labels.

</details>

**Q2. Why can polynomial features make a linear regression unstable, and what do you do about it?**

<details><summary>Answer</summary>

Powers and products of the same inputs are strongly correlated, which raises VIF and the variance of OLS coefficients. The number of columns also grows quickly with degree and feature count, increasing overfitting. Keep degrees low, standardise, choose the degree by cross-validation, and pair the expansion with ridge or lasso; consider splines for smooth curves.

</details>

**Q3. When should you add missing-value indicators?**

<details><summary>Answer</summary>

When missingness carries information, especially under MNAR, where the chance of being missing depends on the missing value. `SimpleImputer(add_indicator=True)` imputes and adds a flag column. Under MCAR the flag adds little. Fit the imputer on training data only, and check that production missingness matches what the training data saw.

</details>

**Q4. How do you build lag and rolling features without temporal leakage?**

<details><summary>Answer</summary>

Use only values available before the prediction time. Shift the series before computing rolling statistics, avoid centred windows, and do not use aggregates computed over the full period. Validate with time-ordered splits such as `TimeSeriesSplit`.

</details>

**Q5. Which encoding would you choose for a categorical column with 10,000 levels?**

<details><summary>Answer</summary>

Avoid plain one-hot, which creates 10,000 sparse columns. Options: out-of-fold target encoding with smoothing, frequency encoding, hashing to a fixed width, grouping rare levels, or learned embeddings if a neural model is justified. Pick by cross-validation and check unseen-category handling.

</details>

**Q6. Do tree models need feature scaling or log transforms?**

<details><summary>Answer</summary>

Generally no. Trees split on thresholds of one feature at a time, so monotonic transforms and rescaling do not change the splits. Distance-, margin-, penalty- and gradient-based models do need scaling. Fit any scaler on training data only.
</details>

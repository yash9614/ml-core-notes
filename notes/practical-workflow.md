# Practical End-to-End ML Workflow

**Run it:** [`code/24`](../code/24_feature_engineering_pipeline.py) implements the split-first, pipeline-based preprocessing described below.

Patterns extracted from Krish Naik notebooks (holiday package prediction, used car price, economic index, diabetes, and other practical exercises).

## Typical flow seen across the materials

1. **Load and inspect** data (`df.head()`, `df.info()`, `df.describe()`)
2. **Clean categorical values** (fix inconsistent labels like ‘Fe Male’ → ‘Female’)
3. **Handle missing values**
   - Numerical: median or mean
   - Categorical: mode
   - Check missing percentage first
   - Learn the fill values from the training split only (see below)
4. **Drop low-value columns** (IDs, high-cardinality names that are not useful, pure noise)
5. **Encode categoricals** (one-hot or label encoding depending on cardinality)
6. **Train/test split** (stratify for classification) — before any step that learns from the data
7. **Scale numerical features** (StandardScaler or MinMaxScaler), fitted on the training part only — critical for distance-based and gradient-based models
8. **Train baseline models** (Linear/Logistic Regression, Decision Tree, Random Forest, Gradient Boosting / XGBoost)
9. **Evaluate** with appropriate metrics (classification report / ROC-AUC for classification; MAE, RMSE, R² for regression)
10. **Tune** with GridSearchCV or RandomizedSearchCV
11. **Interpret** feature importance or SHAP when needed

## Practical missing-value pattern

```python
# Check missing
missing = df.isnull().mean().sort_values(ascending=False)
print(missing[missing > 0])

# Split first, so the fill values are learned from training rows only
from sklearn.model_selection import train_test_split

train_df, test_df = train_test_split(df, test_size=0.25, random_state=42)
train_df, test_df = train_df.copy(), test_df.copy()

# Impute
num_cols = train_df.select_dtypes(include="number").columns
cat_cols = train_df.select_dtypes(include="object").columns

num_fill = train_df[num_cols].median()
train_df[num_cols] = train_df[num_cols].fillna(num_fill)
test_df[num_cols] = test_df[num_cols].fillna(num_fill)

for col in cat_cols:
    mode_fill = train_df[col].mode()[0]
    train_df[col] = train_df[col].fillna(mode_fill)
    test_df[col] = test_df[col].fillna(mode_fill)
```

Imputing the whole DataFrame before splitting (`df[num_cols].fillna(df[num_cols].median())`) lets test rows influence the median or mode, which is leakage. A `SimpleImputer` inside a `Pipeline` learns the fill values on training folds only.

## Regression-specific notes

- Drop columns that are pure identifiers or have extremely high cardinality unless they are engineered into useful features.
- Always report MAE and RMSE (and R²) — MAE is often more interpretable to stakeholders.
- Check residual plots. Systematic patterns mean the linear form or the feature set is incomplete.
- For price prediction or forecasting tasks, tree-based models (Gradient Boosting / XGBoost) frequently outperform plain linear regression once non-linearities appear.

## Industrial relevance

- Always inspect data quality before modeling. Inconsistent categories and missing values are common in real datasets.
- Use pipelines so preprocessing is reproducible and leakage-free.
- Start with simple baselines before jumping to complex models.
- Document assumptions (how missing values were handled, why certain features were dropped).
- In production, the same preprocessing steps must be applied at inference time — pipelines or feature stores help.

## From the reference course: preprocessing patterns from the practical notebooks

Source: the holiday-package notebooks (AdaBoost, Random Forest, Gradient Boosting, XGBoost classification), the car-price notebooks (regression) and the Algerian forest fires practical.

1. **Fix inconsistent categories** before encoding. The holiday-package data has `"Fe Male"` for `"Female"` and `"Single"` for `"Unmarried"`; left alone, each becomes its own one-hot column.
2. **Impute by column type:** median for continuous columns, mode for discrete and categorical columns.
3. **Engineer combined features:** `TotalVisiting = NumberOfPersonVisiting + NumberOfChildrenVisiting`.
4. **Group columns:** numeric vs categorical by dtype; within numeric, discrete (few unique values, e.g. ≤ 25) vs continuous.
5. **One preprocessor for all columns** with `ColumnTransformer`:

```python
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

preprocessor = ColumnTransformer([
    ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore"), cat_features),
    ("scaler", StandardScaler(), num_features),
])
X_train_t = preprocessor.fit_transform(X_train)
X_test_t = preprocessor.transform(X_test)
```

   Trees do not need scaling, but distance-based and margin-based models (KNN, SVM) and regularised linear models do.
6. **Drop redundant features** with the correlation filter (threshold 0.85) from the forest fires practical: [03 regularization](03-regularization.md#from-the-reference-course-the-algerian-forest-fires-practical).
7. **Compare several models** on the same split and metrics, then tune the best few.

The packaging of these steps into a reusable project is covered in [17 end-to-end ML projects](17-end-to-end-ml-projects.md).

## Interview questions

1. Walk through the steps you would take when you receive a new tabular dataset.
2. How do you decide between median and mean for imputing numerical features?
3. Why is it important to handle inconsistent categorical labels before encoding?
4. What is data leakage and how do you prevent it during preprocessing?
5. When would you use a Pipeline in sklearn?
6. For a used-car price prediction problem, what features would you drop or engineer, and which models would you try first?

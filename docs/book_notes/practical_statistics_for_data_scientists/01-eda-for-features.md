# 01 Exploratory data analysis for features (book chapter 1 and the distribution half of chapter 2)

[Index](README.md) · Previous: [00 Foundations](00-foundations-for-ml.md) · Next: [02 Sampling, leakage and experiments](02-sampling-leakage-and-experiments.md)

Chapter 1 of the book is "look at the data before you model it". This note keeps what changes a modelling decision. Runnable checks: [`code/15`](../../../code/15_eda_for_features.py). Math: [ML_MATH `1, `11, `17](../../ML_MATH.md).

```mermaid
flowchart LR
    T[Identify column types] --> L[Location and spread<br/>robust vs classical]
    L --> D[Shape: histogram, density, QQ]
    D -->|skewed or long-tailed| X[Transform or robust model]
    D --> O[Outliers: error or signal?]
    O --> R[Relationships:<br/>correlation, 2-D bins, tables]
    R --> F[Feature decisions:<br/>scale, encode, bin, drop, combine]
```

## Rectangular data and column types

- The unit of modelling is a **data frame**: records (rows) × features (columns), with one **outcome** column in supervised work. Non-rectangular data (text, images, graphs, time series) is first turned into a table of features.
- **Numeric** columns are continuous (real-valued) or discrete (counts). **Categorical** columns are nominal, or **ordinal** when the order matters (low, medium, high). A column's type, not its storage format, decides the encoding: a zip code stored as an integer is categorical.
- **Binary** columns are categorical with two levels and can go in as 0/1 directly.
- Ask what the **index** means. A time or ID index can leak information (see note 02).

## Location: pick an estimate that survives the data

| Estimate | Sensitive to outliers? | Use when |
|---|---|---|
| Mean | very | symmetric, clean data; needed for formulas |
| Trimmed mean | slightly | drop a fixed share from each end; used in scoring (judges' scores) |
| Median | no | skewed data such as income, prices, latency |
| Weighted mean / weighted median | depends | rows count differently, e.g. unequal sample sizes |

A large gap between mean and median is the quickest skew detector. [`code/15`](../../../code/15_eda_for_features.py) shows a mean of about 78,000 against a median near 35,000 after only five extreme rows.

## Variability

- **Variance and standard deviation** divide by $n-1$ (degrees of freedom) because deviations are measured from an estimated mean. They are outlier-sensitive.
- **Mean absolute deviation, median absolute deviation (MAD) and the interquartile range (IQR)** are robust. Scaled MAD ($1.4826 \times$ MAD) estimates the standard deviation for normal data.
- **Percentiles** describe the whole shape. Quartiles and the IQR drive the boxplot's whiskers (1.5 × IQR rule).

## Looking at the shape

- **Histogram / frequency table:** bin width changes the story; try two.
- **Density plot:** a smoothed histogram, good for comparing groups.
- **Boxplot:** median, quartiles and flagged outliers side by side; ideal for numeric-by-category checks (does the outcome differ across levels?).
- **Bar charts** for categories; the mode is the most common level; the expected value of a category is level × probability when levels have numeric meaning.
- **QQ-plot:** sorted data against normal quantiles. A straight line means roughly normal; S-shapes or curved tails mean skew or heavy tails. [`code/15`](../../../code/15_eda_for_features.py) turns it into a number (correlation of the plot): 0.999 normal, 0.96 for a heavy-tailed $t$, 0.80 for lognormal.

## Distributions that matter for models

- **Skew and long tails:** income, prices, counts and durations are usually right-skewed. Linear models and distance methods suffer; trees do not care. A log (or square-root) transform often turns a poor linear fit into a good one: in the script, cross-validated $R^2$ goes from 0.54 to 0.97 when the feature is logged.
- **Heavy tails mean extremes are normal.** Do not delete them automatically; they may be the thing you want to predict (fraud, large claims).
- **Normal** matters less than people think: the data need not be normal, but errors of means and residuals of small-sample inference benefit from it. The central limit theorem rescues averages of many rows.
- **Student's $t$** has heavier tails than the normal and is used for small-sample intervals and for t-statistics of regression coefficients.
- **Binomial / Poisson / exponential / Weibull:** binary outcomes (logistic regression), counts per interval (Poisson regression), time between events (exponential) and time to failure with changing hazard (Weibull). Picking the right family is what generalized linear models are about.

## Outliers: error or signal?

1. **Is it a data error** (a sensor reset, a unit slip, 999 for missing)? Fix or mark missing.
2. **Is it a real but rare case?** Keep it. Consider a robust loss (Huber) or a tree model.
3. **Is it the target** (anomaly detection)? Then outlier scores are the product.
4. The three common rules disagree on skewed data: in the script, $\lvert z\rvert > 3$ flags 5 rows, the robust-$z$ rule 28, and the IQR rule 42 on the raw scale but 13 after a log transform. Choose the scale first, then the rule.

## Relationships between variables

- **Pearson correlation** measures linear association, in $[-1, 1]$. It is outlier-sensitive (one bad point took 0.89 to 0.14 in the script) and blind to curves ($y = x^2$ gives about 0). **Spearman/Kendall** use ranks and survive monotone nonlinearity and outliers, but not a U shape.
- **Correlation matrix** for screening redundant features; a heat map helps past about 15 columns. Correlation is not causation, and it is not a variable-importance measure either.
- **Scatterplots overplot** at big $n$: use hexagonal binning or contour plots to see density (the script's densest bin holds a quarter of 20,000 points).
- **Two categorical variables:** a contingency table, then compare observed with expected counts (a chi-square view). Large departures mean the features carry information about each other or the outcome.
- **Numeric by categorical:** boxplots or violin plots by level.

## Feature decisions this leads to

| Finding | Typical action |
|---|---|
| Right-skewed positive numeric | log or sqrt transform for linear/KNN models |
| Wildly different scales | standardize for KNN, K-means, PCA, SVM, regularized models |
| High-cardinality categorical | group levels, target-encode out of fold, or hashing |
| Two features correlated $> 0.9$ | drop one, combine, or regularize |
| Constant or near-constant column | drop |
| Many missing values | add a missing-indicator; impute inside the CV pipeline |
| Nonlinear but monotone relation | spline, tree model, or transform |

## Check yourself

1. Why divide by $n-1$ in the sample variance?
2. Your income column has mean 78k and median 35k. What do you do before a linear model?
3. Name two cases where Pearson correlation is near zero but the variables are strongly related.
4. Why might the IQR rule flag different rows before and after a log transform?

More: [round 2 interview bank, EDA section](../../../interview/book_ml_questions_round2.md#eda-and-distributions).

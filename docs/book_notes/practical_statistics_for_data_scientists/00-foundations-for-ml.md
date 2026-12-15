# 00 Foundations for ML (book chapters 1–3)

[Index](README.md) · Next: [Ch 4 Regression](ch4-regression-and-prediction.md)

Chapters 1–3 of the book are statistics, but several ideas there are what make ML models trustworthy. This note keeps only the ML-relevant parts.

## Exploratory data analysis before modelling

- **Data types decide the model input.** Continuous, discrete, categorical (nominal) and ordinal columns need different handling: scale the numeric ones, encode the categorical ones, and keep the order of ordinal ones when it matters.
- **Robust summaries** (median, trimmed mean, MAD, IQR) show the centre and spread without being dragged by outliers. A large gap between mean and median is a skew warning before you fit a regression.
- **Look at distributions and pairs.** Histograms, boxplots, density plots, scatterplots, hexbin plots for large data, contingency tables for two categoricals, and boxplots or violin plots for numeric vs categorical.
- **Correlation matrix** flags redundant features early (multicollinearity in ch. 4) and is the matrix PCA decomposes in ch. 7 when features are standardized. Pearson correlation only measures linear association and is sensitive to outliers; Spearman and Kendall use ranks.

## Sampling, bias and why holdout data matters

- **Random sampling beats big but biased data.** A model is only as representative as the rows it learned from. Selection bias, self-selection and survivorship bias all produce training data that differs from the population you will score.
- **Data snooping and the vast search effect.** If you try enough models, features or subgroups, something will look good by chance. The defence is a holdout set the search never touched.
- **Target shuffling.** Re-run the whole modelling procedure on shuffled labels many times. If your real score is not clearly better than the shuffled scores, the "pattern" is noise. See [`code/14`](../../../code/14_bias_variance_and_resampling.py).
- **Regression to the mean.** Extreme performers in one period tend to be closer to average in the next because luck does not repeat. It is why a model selected for its best validation score usually does a bit worse in production.

## Sampling distributions and the bootstrap

- The **sampling distribution** of a statistic (a mean, a coefficient, an AUC) describes how much it would vary across samples. Its standard deviation is the **standard error**; for a mean it is $s/\sqrt{n}$, so quadrupling the data halves the error.
- The **bootstrap** estimates that variability by resampling the data with replacement. It needs no formula, so it works for medians, AUCs or a whole model pipeline. Bagging (ch. 6) is the bootstrap applied to model fitting.
- A **confidence interval** from the bootstrap is just the middle 90% or 95% of the resampled statistics.

## Testing ideas that carry into ML

- **A/B tests** compare two treatments with randomisation; model comparisons on the same test set are a paired version of the same idea.
- **Permutation tests** shuffle labels to build a null distribution. Permutation feature importance (ch. 6) uses the same trick on one column.
- **Multiple testing.** Testing 20 features at $\alpha = 0.05$ gives about one false positive by chance. Adjust (Bonferroni, false discovery rate) or validate on new data.
- **Multi-arm bandits** balance exploring options and exploiting the current best, the online cousin of model selection.
- **Power and sample size** explain why small test sets give noisy model comparisons: a 1-point accuracy gain on 200 rows is within noise.

## Where this shows up in the repo

- [notes/12-metrics-and-validation.md](../../../notes/12-metrics-and-validation.md): cross-validation and leakage.
- [notes/overfitting-underfitting.md](../../../notes/overfitting-underfitting.md): bias and variance.
- [ML_MATH §19](../../ML_MATH.md#19-resampling-bootstrap-and-cross-validation): bootstrap and CV math.

## Check yourself

1. Why can a model trained on a huge but self-selected sample still fail?
2. What does target shuffling tell you that a single holdout score does not?
3. How would you put a confidence interval on a model's test AUC?

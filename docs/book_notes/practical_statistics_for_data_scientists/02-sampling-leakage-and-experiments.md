# 02 Sampling, leakage, the bootstrap and experiments (book chapters 2–3)

[Index](README.md) · Previous: [01 EDA for features](01-eda-for-features.md) · Next: [Ch 4 Regression](ch4-regression-and-prediction.md)

[00 Foundations](00-foundations-for-ml.md) gave the one-page version. This note goes deeper on the parts that decide whether a model's reported score can be believed. Runnable checks: [`code/16`](../../../code/16_sampling_leakage_experiments.py), [`code/14`](../../../code/14_bias_variance_and_resampling.py). Math: [ML_MATH `19](../../ML_MATH.md#19-resampling-bootstrap-and-cross-validation).

```mermaid
flowchart TD
    P[Population you will score] --> S[Sample you can get]
    S -->|selection bias| B1[Training data differs from population]
    S --> SP[Split train / validation / test]
    SP -->|leakage| B2[Information from validation or future in training]
    SP --> M[Model + tuning]
    M -->|data snooping| B3[Optimistic validation score]
    M --> E[Estimate uncertainty:<br/>bootstrap, CV, standard error]
    E --> X[Experiments: A/B, bandits]
```

## Sampling and bias

- **Random sampling** gives each record an equal chance of selection. A large non-random sample is usually worse than a small random one, because bias does not shrink with $n$.
- **Stratified sampling** draws from subgroups (strata) separately, which guarantees rare groups appear and cuts variance. In ML it is **stratified splitting** and **stratified K-fold** for a rare class.
- **Sample bias** (the sample misrepresents the population) comes from convenience samples, self-selection, survivorship, or training only on cases that were approved or observed.
- **Selection bias from your own selection.** Choosing rows or features by outcome contaminates the result. In the script, a slope of 1.99 becomes 0.92 once only rows with large outcomes are kept.
- **Regression to the mean:** extreme observations are followed by less extreme ones. Models picked on their best validation score regress the same way.
- **Vast search effect:** the more models, features and subgroups you check, the more likely one looks good by luck. Defence: hold out data the search never touched, report the number of things tried, use target shuffling.

## Data leakage

Leakage means the model sees information at training time that will not exist at prediction time. The book discusses it as part of bias and overfitting; the habits below are the practical version.

| Leak | Example | Prevention |
|---|---|---|
| Preprocessing on all rows | scaler, imputer or feature selector fit before the split | put every step in a Pipeline fit on training folds only |
| Target in disguise | a "refund issued" column predicting churn | ask when each feature becomes known |
| Future information | random split on time series | split by time, validate forward |
| Same entity in train and test | one customer's rows on both sides | grouped splits (GroupKFold) |
| Tuning on the test set | repeated peeking | nested CV, or a final untouched test set used once |

[`code/16`](../../../code/16_sampling_leakage_experiments.py) shows two. Picking the 20 best of 2,000 *noise* columns before cross-validation gives about 0.78 accuracy (truth 0.50); doing the selection inside a pipeline gives about 0.59, near chance. And rows from the same customer split across folds give 0.83, but grouped folds give 0.42.

## Sampling distributions and the central limit theorem

- A statistic computed on many samples has a **sampling distribution**. Its standard deviation is the **standard error**, $\sigma/\sqrt{n}$ for a mean.
- Do not confuse the **data distribution** (individual rows, can be skewed) with the **sampling distribution of the mean** (narrow, nearly normal at moderate $n$). In the script, means of an exponential population have skew 0.82 at $n=5$, 0.36 at $n=30$ and 0.10 at $n=300$, with standard errors matching $s/\sqrt{n}$.
- ML consequence: the noise in a test-set metric shrinks only as $1/\sqrt{n_{\text{test}}}$, so small test sets cannot rank close models.

## The bootstrap

- Resample the observed rows **with replacement** many times, recompute the statistic each time, and read the spread.
- Gives standard errors and confidence intervals for medians, correlations, AUC, coefficients, or an entire pipeline, with no formula and no normality assumption.
- Percentile interval: take the 2.5th and 97.5th percentiles of the resampled statistics for a 95% interval.
- It is also the engine of **bagging** (ch. 6) and gives **out-of-bag** samples (about 37% of rows per resample).
- The bootstrap cannot fix a biased or tiny sample; it reuses what you have.

## Confidence intervals

A 95% interval is a procedure that, repeated over many samples, covers the true value 95% of the time; it is not a statement that this interval has a 95% chance of containing it. In ML you meet them as error bars on a CV score, on a coefficient, and on a test-set metric.

## Experiments: A/B tests, hypothesis tests, resampling

- **A/B test:** randomly assign units to treatments, measure one pre-chosen metric, and compare. Randomization is what makes the difference causal.
- **Hypothesis test:** assume the null (no effect), measure how surprising the data are. The **p-value** is the probability of a difference at least this large *if the null were true*; it is not the probability the null is true, and it says nothing about effect size.
- **Permutation test:** shuffle group labels many times to build the null distribution. [`code/16`](../../../code/16_sampling_leakage_experiments.py) gets $p \approx 0.038$ against $0.031$ from the z-test on the same 5.2% vs 6.2% data.
- **Type 1 error** (false positive, rate $\alpha$) and **type 2 error** (false negative, rate $\beta$); **power** $= 1 - \beta$.
- **Multiple testing:** test $m$ hypotheses at level $\alpha$ and you expect $m\alpha$ false positives. The script found 10 "significant" of 100 null features. Bonferroni ($\alpha/m$) and Benjamini–Hochberg (false discovery rate) both removed them.
- **Power and sample size:** detecting a 5% → 6% lift needs about 8,200 per arm; 5% → 5.5% needs about 31,000. Smaller effects need quadratically more data.
- **Degrees of freedom** are the number of values free to vary after estimating parameters. They appear as $n-1$, $n-p-1$ and in t, chi-square and F distributions.
- **t-tests, ANOVA, chi-square** are the classical tools for comparing means, many groups, and counts. ANOVA's F-statistic compares between-group to within-group variation; it is the same decomposition regression uses for $R^2$.
- **Multi-armed bandits** shift traffic toward winning options while the test runs, trading a cleaner estimate for fewer wasted impressions. In the script, Thompson sampling gets about 389 conversions against about 324 for an even split, sending 5,000 of 6,000 pulls to the best arm.

## Check yourself

1. Why is a leaky pipeline's cross-validation score above chance on pure noise?
2. What does the standard error of a test-set accuracy depend on?
3. When would you choose a bandit over an A/B test?
4. If you test 40 features and 3 look significant at 0.05, what do you do next?

More: [round 2 interview bank, sampling and experiments](../../../interview/book_ml_questions_round2.md#sampling-leakage-and-experiments).

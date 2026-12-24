# Statistics Interview Q&A for ML and Data Science

Answered statistics questions that come up in ML and data science interviews, written to be said out loud: a crisp answer first, then the formula, intuition, trade-offs and gotchas. Questions already covered in the book banks ([book_ml_questions.md](book_ml_questions.md), [book_ml_questions_round2.md](book_ml_questions_round2.md)) — such as p-value definitions, type I/II errors, peeking, the bootstrap and trimmed means — are not repeated here; this set adds the tests, distributions and estimation questions those banks leave out.

Background notes: [book foundations](../docs/book_notes/practical_statistics_for_data_scientists/00-foundations-for-ml.md), [EDA for features](../docs/book_notes/practical_statistics_for_data_scientists/01-eda-for-features.md), [sampling, leakage and experiments](../docs/book_notes/practical_statistics_for_data_scientists/02-sampling-leakage-and-experiments.md).

| Section | Questions |
|---|---|
| [Descriptive statistics and distributions](#descriptive-statistics-and-distributions) | ST1–ST10 |
| [Sampling, estimation and confidence intervals](#sampling-estimation-and-confidence-intervals) | ST11–ST18 |
| [Hypothesis testing](#hypothesis-testing) | ST19–ST28 |
| [A/B testing and experiments](#ab-testing-and-experiments) | ST29–ST34 |
| [Probability, Bayes, MLE and MAP](#probability-bayes-mle-and-map) | ST35–ST40 |

## Descriptive statistics and distributions

**ST1. Mean, median and mode — when is each the right summary?**  
The **mean** uses every value and is best for roughly symmetric data without extreme outliers. The **median** is the middle value and is robust to outliers and skew, so it suits incomes or prices. The **mode** is the most frequent value and works for categorical data. Gotcha: for a right-skewed distribution, mean > median; report both.

**ST2. Standard deviation vs variance vs standard error?**  
Variance is the average squared deviation from the mean, $s^2 = \frac{1}{n-1}\sum_i (x_i - \bar{x})^2$; the standard deviation $s$ is its square root, in the original units. The **standard error** measures the variability of an estimate, for a mean $\text{SE} = s/\sqrt{n}$. SD describes spread of data; SE describes uncertainty of a statistic and shrinks as $n$ grows.

**ST3. What is a z-score and what is it used for?**  
$z = \frac{x - \mu}{\sigma}$ expresses how many standard deviations a value is from the mean. Uses: comparing values on different scales, standardising features, and outlier screening. Gotcha: the $|z| > 3$ rule assumes roughly normal data and misleads on skewed distributions.

**ST4. Covariance vs correlation?**  
Covariance $\text{Cov}(x, y) = \frac{1}{n-1}\sum_i (x_i - \bar{x})(y_i - \bar{y})$ shows whether two variables move together, but its size depends on units. Correlation standardises it:

$$r = \frac{\text{Cov}(x, y)}{s_x s_y}, \qquad -1 \le r \le 1$$

Gotcha: zero correlation means no **linear** relationship; a U-shaped relationship can have $r \approx 0$.

**ST5. Skewness and kurtosis — what do they tell you?**  
**Skewness** measures asymmetry: positive (right) skew has a long right tail. **Kurtosis** measures tail heaviness; excess kurtosis compares tails with the normal distribution (excess 0). They guide transforms (log for right-skewed positive data) and flag heavy tails that break normal-based assumptions.

**ST6. Describe the normal distribution and the empirical rule.**  
A symmetric bell curve defined by mean $\mu$ and standard deviation $\sigma$. About 68% of values lie within $1\sigma$, 95% within $2\sigma$, and 99.7% within $3\sigma$. Many estimators become approximately normal in large samples by the central limit theorem, which is why normal-based intervals are common.

**ST7. Binomial vs Poisson distribution?**  
**Binomial:** number of successes in $n$ independent trials with success probability $p$; mean $np$, variance $np(1-p)$. Example: clicks out of 100 emails. **Poisson:** count of events in a fixed interval when events occur independently at an average rate $\lambda$; mean = variance = $\lambda$. Example: support tickets per hour. Gotcha: real count data is often **overdispersed** (variance > mean), where Poisson underestimates uncertainty.

**ST8. Law of large numbers vs central limit theorem?**  
The **LLN** says the sample mean approaches the true mean as $n$ grows. The **CLT** says the sampling distribution of the mean becomes approximately normal for large $n$, regardless of the population's shape (given finite variance). LLN is about where the estimate goes; CLT is about the shape of its uncertainty.

**ST9. What is the exponential distribution used for?**  
It models the waiting time between events in a Poisson process, with rate $\lambda$ and mean $1/\lambda$. It is memoryless. Example: time between customer arrivals.

**ST10. How do you detect and handle outliers statistically?**  
Detect with boxplots and the $1.5 \times \text{IQR}$ rule, robust z-scores using the median and MAD, or model-based methods. Handle by checking whether they are errors or real, then correcting, capping (winsorising), transforming, using robust models or losses, or keeping them and reporting their effect. Gotcha: deleting outliers without understanding them can remove the most important cases, such as fraud.

## Sampling, estimation and confidence intervals

**ST11. What makes a sample representative?**  
Every unit in the target population should have a known, ideally equal, chance of selection (random sampling), or known inclusion probabilities (stratified sampling). Non-random samples — self-selected surveys, convenience samples — introduce bias that more data does not fix.

**ST12. Simple random vs stratified vs cluster sampling?**  
**Simple random:** every unit equally likely. **Stratified:** split into groups (strata) and sample within each, guaranteeing representation of small groups. **Cluster:** sample whole groups (for example stores) and observe units inside them; cheaper, but units within clusters are similar, so effective sample size is smaller.

**ST13. What are common sampling biases?**  
Selection bias (sample differs systematically from the population), survivorship bias (only survivors are observed), non-response bias, and undercoverage. Example: analysing only customers who stayed ignores those who churned.

**ST14. What is an estimator, and what do unbiased, consistent and efficient mean?**  
An estimator is a rule that computes an estimate from data. **Unbiased:** its expected value equals the true parameter. **Consistent:** it converges to the true value as $n$ grows. **Efficient:** it has the smallest variance among comparable estimators. Trade-off: a slightly biased estimator can have lower variance and lower error overall (for example ridge regression).

**ST15. Confidence interval for a mean when $\sigma$ is unknown?**  
$$\bar{x} \pm t_{n-1,\,1-\alpha/2} \cdot \frac{s}{\sqrt{n}}$$
Use the $t$ distribution because $s$ is estimated; for large $n$, $t$ approaches $z$. Interpretation: if the procedure were repeated many times, about 95% of such intervals would contain the true mean.

**ST16. Confidence interval for a proportion?**  
For large samples, $\hat{p} \pm z_{1-\alpha/2}\sqrt{\frac{\hat{p}(1-\hat{p})}{n}}$. Gotcha: this approximation is poor when $n$ is small or $\hat{p}$ is near 0 or 1; use exact or Wilson intervals then.

**ST17. What happens to a confidence interval when the sample size quadruples?**  
The standard error halves because it depends on $\sqrt{n}$, so the interval becomes about half as wide. Confidence level and variability also affect width: higher confidence means a wider interval.

**ST18. Confidence interval vs prediction interval vs credible interval?**  
A confidence interval covers a **parameter** (such as a mean) with a stated long-run frequency. A prediction interval covers a **new observation** and is wider because it includes individual noise. A **credible interval** is Bayesian: given the prior and data, the parameter lies in it with the stated probability.

## Hypothesis testing

**ST19. Null and alternative hypotheses — how do you set them up?**  
The **null** $H_0$ is the default claim, usually "no difference" or "no effect". The **alternative** $H_1$ is what you want to detect. You compute how surprising the data would be under $H_0$ and reject $H_0$ if the p-value is below $\alpha$. Failing to reject is not proof that $H_0$ is true.

**ST20. One-tailed vs two-tailed tests?**  
A two-tailed test detects a difference in either direction. A one-tailed test detects a difference in one pre-specified direction and has more power for that direction, but cannot detect an effect in the other direction. Choose before seeing the data; switching after the fact inflates false positives.

**ST21. t-test vs z-test?**  
Both compare means. Use a **z-test** when the population standard deviation is known or the sample is large. Use a **t-test** when $\sigma$ is unknown and estimated from the sample, especially for small samples; the $t$ distribution has heavier tails.

| Variant | Use |
|---|---|
| One-sample t-test | Sample mean vs a known value |
| Two-sample (independent) t-test | Means of two separate groups |
| Paired t-test | Same units measured twice (before/after) |
| Welch's t-test | Two groups with unequal variances |

**ST22. When do you use a chi-square test?**  
For categorical data. **Goodness of fit:** does observed category frequency match an expected distribution? **Independence:** are two categorical variables associated in a contingency table?

$$\chi^2 = \sum \frac{(O - E)^2}{E}$$

Gotcha: expected counts should not be too small (a common rule is at least 5); use Fisher's exact test for small tables.

**ST23. What does ANOVA test, and why not run many t-tests?**  
ANOVA tests whether **three or more** group means are equal, comparing between-group variance with within-group variance using the F statistic. Running many pairwise t-tests inflates the chance of false positives; if ANOVA is significant, follow up with corrected pairwise comparisons (for example Tukey).

**ST24. Choosing a statistical test — a quick decision flow**

```mermaid
flowchart TD
    Q[What is the outcome?] --> C{Categorical?}
    C -->|Yes| CHI[Chi-square or Fisher's exact test]
    C -->|No: numeric| G{How many groups?}
    G -->|One| ONE[One-sample t-test or z-test]
    G -->|Two| P{Paired?}
    P -->|Yes| PT[Paired t-test]
    P -->|No| TT[Two-sample / Welch t-test]
    G -->|Three or more| AN[ANOVA]
    TT -. non-normal small sample .-> MW[Mann-Whitney U]
    PT -. non-normal small sample .-> W[Wilcoxon signed-rank]
```

**ST25. Parametric vs non-parametric tests?**  
Parametric tests (t-test, ANOVA) assume a distribution, often normality, and are more powerful when assumptions hold. Non-parametric tests (Mann–Whitney U, Wilcoxon signed-rank, Kruskal–Wallis) use ranks, need fewer assumptions, and are useful for skewed data, outliers or ordinal outcomes. Trade-off: slightly less power when parametric assumptions are valid, and they test differences in distributions/ranks rather than means directly.

**ST26. Statistical significance vs practical significance?**  
With large samples, tiny, unimportant differences can be statistically significant. Always report **effect size** (for example difference in means, Cohen's $d$, lift) and a confidence interval alongside the p-value.

**ST27. What assumptions should you check before a t-test?**  
Independent observations, approximately normal data or large enough samples, and equal variances for the standard two-sample test (otherwise use Welch's). Dependence, such as repeated measurements on the same user, needs paired or clustered methods.

**ST28. What is the relationship between confidence intervals and hypothesis tests?**  
For a two-sided test at level $\alpha$, rejecting $H_0$ is equivalent to the $(1-\alpha)$ confidence interval for the difference excluding the null value (often 0). Intervals also show the range of plausible effect sizes, which a p-value alone does not.

## A/B testing and experiments

**ST29. How do you design an A/B test?**  
1. Define the metric and the hypothesis. 2. Choose the minimum detectable effect, significance level and power. 3. Compute the sample size. 4. Randomly assign units to control and treatment. 5. Run for the planned duration. 6. Analyse once, report effect size and confidence interval, and check guardrail metrics.

**ST30. What affects the required sample size?**  
Smaller detectable effects, higher power, lower $\alpha$, and higher variance all require more data. For comparing two proportions, roughly:

$$n \propto \frac{(z_{1-\alpha/2} + z_{1-\beta})^2 \, [p_1(1-p_1) + p_2(1-p_2)]}{(p_1 - p_2)^2}$$

Halving the detectable difference roughly quadruples the sample size.

**ST31. What is the multiple comparisons problem in experiments?**  
Testing many metrics, segments or variants increases the chance of at least one false positive. Control it with corrections (Bonferroni for strict control, Benjamini–Hochberg for false discovery rate), pre-register the primary metric, and treat subgroup findings as hypotheses to confirm.

**ST32. What is Simpson's paradox?**  
A trend that appears in aggregated data can reverse or disappear when the data is split into groups, often because group sizes or a confounding variable differ. Example: a treatment looks worse overall but better within each segment. Always check important segments and the randomisation balance.

**ST33. What can go wrong with randomisation?**  
Sample ratio mismatch (group sizes differ from the planned split, suggesting assignment or logging bugs), interference between units (users influencing each other), novelty effects, and assignment at the wrong level (for example by session instead of user). Check the split and covariates before trusting results.

**ST34. How do you compare A/B testing with causal inference from observational data?**  
Randomised experiments balance confounders by design and support causal claims. Observational methods (regression adjustment, matching, propensity scores, difference-in-differences) estimate effects when experiments are impossible, but depend on assumptions about unmeasured confounding. See [notes/19-causal-inference-and-uplift.md](../notes/19-causal-inference-and-uplift.md).

## Probability, Bayes, MLE and MAP

**ST35. State Bayes' theorem and give an example.**  
$$P(A \mid B) = \frac{P(B \mid A)\,P(A)}{P(B)}$$
Example: a disease affects 1% of people; a test has 99% sensitivity and 95% specificity. If someone tests positive:

$$P(D \mid +) = \frac{0.99 \times 0.01}{0.99 \times 0.01 + 0.05 \times 0.99} \approx 0.167$$

Only about 17% — because the disease is rare, false positives outnumber true positives. This is the **base-rate** lesson behind rare-event classification.

**ST36. Conditional probability vs joint probability vs independence?**  
Joint $P(A \cap B)$ is the probability both happen. Conditional $P(A \mid B) = P(A \cap B)/P(B)$ is the probability of $A$ given $B$. $A$ and $B$ are **independent** if $P(A \cap B) = P(A)P(B)$, equivalently $P(A \mid B) = P(A)$. Gotcha: mutually exclusive events with positive probability are not independent.

**ST37. What is maximum likelihood estimation (MLE)?**  
MLE chooses the parameters that make the observed data most probable: $\hat{\theta} = \arg\max_\theta L(\theta \mid \text{data})$, usually by maximising the log-likelihood. Logistic regression and many other models are fitted this way. Minimising squared error corresponds to MLE under Gaussian noise; minimising log loss corresponds to MLE for Bernoulli outcomes.

**ST38. MLE vs MAP?**  
**MAP** (maximum a posteriori) maximises the posterior, which combines the likelihood with a **prior**: $\hat{\theta}_{MAP} = \arg\max_\theta \; p(\text{data} \mid \theta)\,p(\theta)$. MAP with a Gaussian prior corresponds to L2 (ridge) regularisation; a Laplace prior corresponds to L1 (lasso). With a flat prior, MAP equals MLE.

**ST39. Frequentist vs Bayesian interpretation?**  
Frequentists treat parameters as fixed and describe uncertainty through repeated sampling (confidence intervals, p-values). Bayesians treat parameters as random variables with distributions and update beliefs from prior to posterior as data arrives. Bayesian methods naturally express prior knowledge but depend on the prior and can be computationally heavier.

**ST40. What is the law of total probability?**  
If $B_1, \dots, B_k$ partition the sample space, $P(A) = \sum_i P(A \mid B_i) P(B_i)$. It is used to compute the denominator in Bayes' theorem, for example the overall probability of a positive test.

---

Next: [ML Interview Q&A — Advanced Round](ml_interview_qa_advanced.md) · [Case-Study Interview Q&A](case_study_interview_qa.md)

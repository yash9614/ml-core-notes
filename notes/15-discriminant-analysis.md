# Discriminant analysis (LDA and QDA)

Source: *Practical Statistics for Data Scientists* ch. 5 ([chapter note](../docs/book_notes/practical_statistics_for_data_scientists/ch5-classification.md)). Related: [06 naive Bayes](06-naive-bayes.md), [04 logistic regression](04-logistic-regression.md), [11 PCA](11-anomaly-and-pca.md). Math: [ML_MATH §10](../docs/ML_MATH.md#10-naive-bayes-and-discriminant-analysis). Code: [`code/05`](../code/05_naive_bayes_and_lda.py).

## What it is

Linear discriminant analysis is the oldest statistical classifier (Fisher, 1936). It finds a linear combination of the predictors, a **discriminant function**, that separates the classes as much as possible relative to the spread inside each class.

## Fisher's idea

Project every row onto a direction $w$. Good directions put the class means far apart (between-class variance) while keeping each class tight (within-class variance). Maximising the ratio gives

$$
w \propto S_W^{-1}(\mu_1 - \mu_0)
$$

where $S_W$ is the pooled within-class covariance matrix. Scores on $w$ are then compared with a threshold, or turned into class probabilities.

## The probabilistic view

If each class is multivariate normal with its **own mean but a shared covariance**, Bayes' rule gives linear boundaries: that is LDA. Give each class its own covariance and the boundaries become quadratic: that is **QDA**.

| | LDA | QDA | Logistic regression | Naive Bayes |
|---|---|---|---|---|
| Boundary | linear | quadratic | linear (in features) | depends on densities |
| Assumes | normal classes, shared covariance | normal classes | nothing about $X$ | independence within class |
| Parameters | few (one covariance) | many (one per class) | $p + 1$ | per-feature, per-class |
| Strength | stable on small data, gives low-dimensional projection | flexible | robust, interpretable odds | fast, works with categoricals |

**Key formulas.**

- LDA discriminant score for class $c$: $\delta_c(x) = x^\top \Sigma^{-1} \mu_c - \tfrac{1}{2}\mu_c^\top \Sigma^{-1} \mu_c + \ln \pi_c$; assign $x$ to the class with the largest $\delta_c(x)$.
- Because $\Sigma$ is shared, the quadratic term $x^\top\Sigma^{-1}x$ cancels between classes, so the boundary $\delta_1(x) = \delta_0(x)$ is linear.
- QDA uses $\Sigma_c$ per class: $\delta_c(x) = -\tfrac{1}{2}\ln|\Sigma_c| - \tfrac{1}{2}(x-\mu_c)^\top \Sigma_c^{-1}(x-\mu_c) + \ln\pi_c$, which leaves a quadratic boundary.
- Pooled covariance: $S_W = \sum_c \sum_{i \in c} (x_i - \mu_c)(x_i - \mu_c)^\top$.

See also: [ML_MATH §10](../docs/ML_MATH.md#10-naive-bayes-and-discriminant-analysis), [statistics foundations](https://github.com/yash9614/st_aats1).

## When to use it

- Small data with roughly normal, continuous predictors: LDA is stable because it estimates only one covariance matrix.
- **Supervised dimension reduction:** with $K$ classes, LDA gives at most $K - 1$ discriminant axes. Unlike PCA, these axes are chosen to separate the labels.
- As a quick baseline and to see which predictors carry the separation (the weights).
- Prefer logistic regression when predictors are far from normal or include many categoricals; prefer trees or boosting for complex interactions.

## Practical code

```python
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import cross_val_score

lda = LinearDiscriminantAnalysis()
print(cross_val_score(lda, X, y, cv=5).mean())
Z = lda.fit(X, y).transform(X)   # at most K-1 columns: supervised projection
```

## Interview questions

1. LDA vs PCA? PCA maximizes variance ignoring labels; LDA maximizes class separation using labels and gives at most $K-1$ axes.
2. LDA vs QDA? Shared covariance (linear boundary) vs one covariance per class (quadratic boundary, more parameters, higher variance).
3. LDA vs logistic regression? LDA models $X$ given the class (generative) and assumes normality; logistic models $P(y \mid X)$ directly (discriminative) and is more robust when that assumption fails.
4. Why does LDA work well on small data? It pools the covariance across classes, so it estimates few parameters.

More: [book interview bank](../interview/book_ml_questions.md#ch-5-classification).

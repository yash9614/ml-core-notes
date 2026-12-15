# Ch 5 Classification

[Index](README.md) · Previous: [Ch 4 Regression](ch4-regression-and-prediction.md) · Next: [Ch 6 Statistical ML](ch6-statistical-machine-learning.md)

Repo notes this extends: [04 logistic regression](../../../notes/04-logistic-regression.md), [06 naive Bayes](../../../notes/06-naive-bayes.md), [15 discriminant analysis](../../../notes/15-discriminant-analysis.md), [12 metrics](../../../notes/12-metrics-and-validation.md), [class imbalance](../../../notes/class-imbalance.md). Scripts: [05](../../../code/05_naive_bayes_and_lda.py), [06](../../../code/06_logistic_regression_glm.py), [07](../../../code/07_classification_metrics.py), [08](../../../code/08_imbalanced_data.py). Math: [ML_MATH §8, §10, §17](../../ML_MATH.md#8-logistic-regression-sigmoid-odds-log-loss).

## Big picture

Most classifiers produce a **propensity** (a score or probability of belonging to the class of interest), and a **cutoff** turns it into a label. Separating the two is the chapter's main lesson: model quality (ranking, calibration) is one question, the decision threshold is another, and the threshold depends on costs and class rarity.

```mermaid
flowchart LR
    X[Predictors] --> M[Model<br/>NB / LDA / logistic / tree]
    M --> P[Propensity score]
    P --> T{Cutoff}
    T --> L[Predicted label]
    P --> E1[Ranking metrics<br/>AUC, lift]
    L --> E2[Confusion matrix<br/>recall, precision, specificity]
    C[Costs and class rarity] --> T
```

## More than two categories

Many multi-class problems are better solved as a series of binary questions (will the customer churn; if not, will they downgrade?), especially when one class is much rarer or more important than the rest.

## Naive Bayes

- **Exact Bayes** would look up all training rows with exactly the same predictor values. With more than a handful of predictors, no such rows exist.
- **Naive Bayes** assumes predictors are independent within each class, so it multiplies per-predictor conditional probabilities: $P(\text{class}) \times \prod_j P(x_j \mid \text{class})$, then normalises.
- It works directly with categorical predictors. Numeric ones are binned, or modelled with a per-class normal distribution.
- Its probability estimates are biased (because of the independence assumption) but its **ranking** is often good. The book's view: fine for ranking, do not trust the probabilities.
- In [`code/05`](../../../code/05_naive_bayes_and_lda.py) the by-hand naive Bayes probability (0.545) differs from the exact rate in the data (0.502). That gap is the independence assumption at work.

## Discriminant analysis

- **Linear discriminant analysis (LDA)**, from Fisher, finds the linear combination of predictors that maximises between-class separation relative to within-class variation. It uses the pooled covariance matrix.
- Assumes predictors are roughly normal with equal covariance across classes. When the covariances differ, **quadratic discriminant analysis (QDA)** gives each class its own covariance.
- Today it is less used for prediction than logistic regression or trees, but it is still handy for dimension reduction (at most $K-1$ discriminant axes), as a way to weight predictors, and as a fast baseline.

## Logistic regression

- **Response to log-odds:** the probability $p$ goes through odds $p/(1-p)$ and then the log, giving a quantity on $(-\infty, \infty)$ that is modelled as a linear function of the predictors. The sigmoid maps it back.
- **Coefficients** are changes in log-odds; $e^{\beta_j}$ is an odds ratio. Odds ratios are easier to explain than log-odds but harder than probabilities.
- **It is a GLM:** a probability family (binomial) plus a link function (logit). Other GLMs use other families and links (Poisson for counts, probit or complementary log-log links for binary data).
- **Fitting** uses maximum likelihood, solved iteratively, not least squares. **Deviance** plays the role of RSS; AIC and stepwise selection work the same way as in regression.
- **Diagnostics:** partial residual plots and spline terms work as in linear regression. Classic residual plots are less informative because the outcome is binary.
- **Why it is popular:** fast to fit, cheap to score (a dot product and a sigmoid), interpretable, and a good baseline for any binary problem.

## Evaluating classification models

- **Confusion matrix** at a chosen cutoff gives accuracy, **recall / sensitivity** (share of real 1s caught), **specificity** (share of real 0s correctly cleared), and **precision** (share of predicted 1s that are real).
- **The rare-class problem:** with 1% positives, predicting all 0s gives 99% accuracy and zero recall. Accuracy alone is a first step, never the verdict.
- **ROC curve** plots recall against 1 − specificity as the cutoff moves. **AUC** summarises it: 1 is perfect, 0.5 is random, and it equals the chance that a random positive outranks a random negative.
- **Lift** compares the response rate among the top-scored records with the overall rate, usually decile by decile. It answers the business question "if I contact the top 10%, how many more responders do I get than at random?" [`code/07`](../../../code/07_classification_metrics.py) prints lift by decile.
- **Uplift** is a different idea that shares the name: modelling the *difference* a treatment makes for each person, for example from an A/B test, to target people whose behaviour the treatment changes.

## Strategies for imbalanced data

- **Undersample** the abundant class when there is plenty of data; it balances training and speeds it up. **Oversample** (bootstrap) the rare class, or give rare-class rows larger **weights** (the book's preferred, information-preserving option).
- **Data generation:** SMOTE creates synthetic rare-class rows on the line segment between a rare row and one of its nearest rare neighbours. Several SMOTE variants exist in R and Python packages.
- **Cost-based classification:** what matters is the expected cost or profit of each decision, not accuracy. Choose the cutoff that maximises expected value.
- **Explore the predictions:** plot predicted classes over two predictors to see whether the model's decision regions are sensible.
- **Rebalancing changes the probabilities.** A model trained on a 50/50 sample overstates the probability of the rare class. In [`code/08`](../../../code/08_imbalanced_data.py) the mean predicted probability jumps to about 0.43 when the true rate is about 2.4%. Rescale or recalibrate if you need real probabilities.

## Key takeaways

1. Separate the score from the cutoff. Pick the cutoff from costs, not habit.
2. Naive Bayes ranks well even when its probabilities are off.
3. LDA is a covariance-based linear classifier and a dimension reducer.
4. Logistic regression is a GLM fit by maximum likelihood; coefficients are log-odds and $e^{\beta}$ is an odds ratio.
5. Use recall, precision, specificity, AUC and lift together. Accuracy misleads on rare classes.
6. Under-/over-sampling, weights and SMOTE help training, but correct the probabilities afterwards.

Practice questions: [book interview bank, classification section](../../../interview/book_ml_questions.md#ch-5-classification).

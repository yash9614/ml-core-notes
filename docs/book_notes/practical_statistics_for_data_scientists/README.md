# Practical Statistics for Data Scientists: the ML curriculum

Study notes on the machine learning half of *Practical Statistics for Data Scientists*, 2nd edition (Peter Bruce, Andrew Bruce and Peter Gedeck, O'Reilly, 2020). The notes summarise the book in my own words and map each idea onto this repo. They do not reproduce the book; buy or borrow it for the full text and the R/Python listings.

The book's code uses public datasets (house sales, loan data, stock returns). The scripts in [`code/`](../../../code/README.md) re-create each idea with scikit-learn's built-in datasets or synthetic data, so they run offline.

## How the book maps onto this repo

| Book chapter | Book sections | Notes here | Repo topic notes it extends | Scripts |
|---|---|---|---|---|
| 1–3 (foundations used by ML) | EDA, correlation, sampling and selection bias, bootstrap, multiple testing, data snooping | [00 Foundations](00-foundations-for-ml.md), [01 EDA for features](01-eda-for-features.md), [02 Sampling, leakage and experiments](02-sampling-leakage-and-experiments.md) | [12 metrics](../../../notes/12-metrics-and-validation.md), [overfitting](../../../notes/overfitting-underfitting.md) | 14–16 |
| 4 Regression and Prediction | simple and multiple regression, prediction vs confidence intervals, factor variables, interpreting coefficients, diagnostics, polynomial / splines / GAM | [Ch 4](ch4-regression-and-prediction.md) | [02 linear regression](../../../notes/02-linear-regression.md), [03 regularization](../../../notes/03-regularization.md), new [14 diagnostics](../../../notes/14-regression-inference-and-diagnostics.md) | 01–04, 17 |
| 5 Classification | naive Bayes, discriminant analysis, logistic regression and GLMs, evaluation (ROC, AUC, lift), imbalanced data | [Ch 5](ch5-classification.md) | [04 logistic](../../../notes/04-logistic-regression.md), [06 naive Bayes](../../../notes/06-naive-bayes.md), [12 metrics](../../../notes/12-metrics-and-validation.md), [class imbalance](../../../notes/class-imbalance.md), new [15 LDA](../../../notes/15-discriminant-analysis.md) | 05–08, 19 |
| 6 Statistical Machine Learning | KNN, trees, bagging and random forest, boosting and XGBoost, hyperparameters and regularization | [Ch 6](ch6-statistical-machine-learning.md) | [05 KNN](../../../notes/05-knn.md), [08 trees](../../../notes/08-decision-trees.md), [09 ensembles](../../../notes/09-ensembles.md) | 09–11, 14, 18 |
| 7 Unsupervised Learning | PCA (and correspondence analysis), K-means, hierarchical, model-based clustering, scaling and categorical data | [Ch 7](ch7-unsupervised-learning.md) | [10 clustering](../../../notes/10-clustering.md), [11 PCA](../../../notes/11-anomaly-and-pca.md), new [16 model-based clustering and mixed data](../../../notes/16-model-based-clustering-and-mixed-data.md) | 12–13 |

Not in the book but in this repo: SVM, anomaly detectors (Isolation Forest, LOF), SMOTE variants beyond the basic idea, and the coding primitives. The book has no SVM chapter, so SVM math in [ML_MATH §14](../../ML_MATH.md#14-svm-margins-and-kernels) comes from standard sources.

```mermaid
flowchart TD
    F[Ch 1-3 foundations<br/>EDA, bootstrap, bias, multiple testing] --> R[Ch 4 Regression<br/>least squares, inference, diagnostics]
    R --> C[Ch 5 Classification<br/>NB, LDA, logistic, metrics, imbalance]
    R --> S[Ch 6 Statistical ML<br/>KNN, trees, bagging, boosting]
    C --> S
    F --> U[Ch 7 Unsupervised<br/>PCA, K-means, hierarchical, GMM]
    S --> V[Validation everywhere<br/>CV, holdout, regularization]
    C --> V
    U --> V
```

## Reading order

1. [00 Foundations for ML](00-foundations-for-ml.md)
2. [01 EDA for features](01-eda-for-features.md)
3. [02 Sampling, leakage and experiments](02-sampling-leakage-and-experiments.md)
4. [Ch 4 Regression and prediction](ch4-regression-and-prediction.md)
5. [Ch 5 Classification](ch5-classification.md)
6. [Ch 6 Statistical machine learning](ch6-statistical-machine-learning.md)
7. [Ch 7 Unsupervised learning](ch7-unsupervised-learning.md)
8. [Revision points](revision-points.md): the book's key-ideas boxes, condensed

Then test yourself with the [round 1 questions](../../../interview/book_ml_questions.md), the [round 2 questions and flashcards](../../../interview/book_ml_questions_round2.md), and check the derivations in [ML_MATH.md](../../ML_MATH.md).

## Companion pages

| Page | Use it for |
|---|---|
| [ROADMAP](../../../ROADMAP.md) | stage-by-stage study order |
| [Must-know concepts](../../MUST_KNOW_CONCEPTS.md) | 60 concepts in one page |
| [Algorithm comparison](../../ML_ALGORITHM_COMPARISON.md) | choosing a method; bagging vs boosting |
| [Glossary](../../ML_GLOSSARY.md) | 144 terms in plain words |
| [Common pitfalls](../../COMMON_PITFALLS.md) | symptom, cause, fix |
| [Worked examples](../../WORKED_EXAMPLES.md) | 15 hand calculations checked by code |

## The book's point of view in five lines

- Statistics and ML are the same activity with different emphasis: statisticians care about explaining (coefficients, p-values), data scientists about predicting (holdout error). Know which one you are doing.
- With big data, many classical worries (p-values, residual normality, influential points) matter less, while overfitting, leakage and validation matter more.
- Every model is judged on data it did not see: holdout sets, cross-validation, out-of-bag error.
- Simple, interpretable models (regression, trees) are the baseline; ensembles and boosting add accuracy at a cost in interpretability.
- Scaling, encoding and the choice of distance often decide the outcome more than the algorithm does.

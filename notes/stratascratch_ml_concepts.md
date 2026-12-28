# StrataScratch Machine Learning Conceptual Questions

**Run it:** [`code/07`](../code/07_classification_metrics.py) (metrics), [`code/03`](../code/03_model_selection_cv.py) (regularisation and CV) and [`code/14`](../code/14_bias_variance_and_resampling.py) (bias-variance).

> Industry-style questions covering core ML evaluation, regularization, and practical modeling topics.  
> Complements the notes and interview materials in this repository.

## Model Evaluation

**1) Explain precision and recall and when each matters more.**

Precision is the fraction of predicted positives that are truly positive. Recall is the fraction of actual positives that are correctly identified. Prefer high precision when false positives are costly (spam, medical alerts). Prefer high recall when false negatives are costly (fraud, safety). Choose the decision threshold according to the business cost of each error type.

**2) What does a negative R-squared mean?**

R-squared can be negative when a model performs worse than simply predicting the mean of the target. This is common on held-out data or with poorly specified models. It is a useful diagnostic that the model is inferior to a naïve baseline.

**3) How do you detect and mitigate overfitting?**

Signs include a large gap between training and validation performance and high variance across folds. Mitigations: collect more data, add regularization, simplify the model, use early stopping, apply dropout, perform proper cross-validation, and reduce feature dimensionality.

## Regularization and Feature Issues

**4) What is the difference between Ridge and Lasso?**

Ridge (L2) shrinks coefficients toward zero but rarely sets them exactly to zero. Lasso (L1) can set coefficients exactly to zero and therefore performs feature selection. Elastic Net combines both. Use Ridge when many small effects are expected; use Lasso when a sparse solution is plausible.

**5) How do you assess multicollinearity?**

Compute variance inflation factors (VIF > 5–10 is concerning), examine the correlation matrix, and check the condition number of the design matrix. Remedies include dropping redundant features, applying Ridge regularization, using PCA, or performing domain-driven selection. Tree-based models are more robust to multicollinearity than linear models.

**6) How does class imbalance affect model evaluation and what can you do?**

Accuracy becomes misleading. Prefer precision, recall, F-beta, PR-AUC, or cost-sensitive metrics. Techniques include resampling (undersampling, oversampling, SMOTE), class weights, threshold adjustment, and collecting more minority-class data. Always evaluate on a realistic class distribution.

## Practical Modeling

**7) When would you choose a tree-based model over a linear model?**

Tree-based models (Random Forest, Gradient Boosting) handle non-linear relationships, interactions, and mixed data types with less feature engineering. They are often stronger on tabular data. Linear models are preferable when interpretability, extrapolation, or very large sparse feature spaces are critical.

**8) Explain bias-variance tradeoff in the context of model selection.**

High bias models underfit and miss relevant patterns. High variance models overfit and capture noise. The goal is to find the complexity that minimizes total error on unseen data. Cross-validation, regularization, and learning curves help diagnose the regime.

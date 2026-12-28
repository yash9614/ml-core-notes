# Code: the book's ML curriculum, runnable

Short Python scripts that make each idea from *Practical Statistics for Data Scientists* (ch. 1–7, including EDA, sampling, leakage and experiments from ch. 1–3) concrete. They use scikit-learn's built-in datasets or synthetic data, so they run offline in a few seconds each. Each script prints its results and several check themselves with `assert`.

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r code/requirements.txt
python code/01_linear_regression_inference.py
```

Tested with Python 3, numpy 2.5, pandas 3.1, scikit-learn 1.10, scipy 1.18, statsmodels 0.15.

## Scripts

| # | Script | Book | What it shows | Repo note |
|---|---|---|---|---|
| 01 | [linear_regression_inference](01_linear_regression_inference.py) | ch. 4 | normal equation vs sklearn, SEs and p-values, RMSE vs RSE, confidence vs prediction interval, bootstrap CI | [02](../notes/02-linear-regression.md), [14](../notes/14-regression-inference-and-diagnostics.md) |
| 02 | [regression_diagnostics](02_regression_diagnostics.py) | ch. 4 | studentized residuals, leverage, Cook's distance, Breusch–Pagan, VIF, confounding, interaction | [14](../notes/14-regression-inference-and-diagnostics.md) |
| 03 | [model_selection_cv](03_model_selection_cv.py) | ch. 4 | forward stepwise by AIC, k-fold CV, RidgeCV, LassoCV | [03](../notes/03-regularization.md) |
| 04 | [nonlinear_regression](04_nonlinear_regression.py) | ch. 4 | polynomial vs splines vs GAM-like smoothing, extrapolation failure | [03](../notes/03-regularization.md) |
| 05 | [naive_bayes_and_lda](05_naive_bayes_and_lda.py) | ch. 5 | naive Bayes by hand vs CategoricalNB, Fisher's LDA direction by hand, LDA vs QDA | [06](../notes/06-naive-bayes.md), [15](../notes/15-discriminant-analysis.md) |
| 06 | [logistic_regression_glm](06_logistic_regression_glm.py) | ch. 5 | GLM binomial, odds ratios, log loss by hand, gradient descent | [04](../notes/04-logistic-regression.md) |
| 07 | [classification_metrics](07_classification_metrics.py) | ch. 5 | recall, specificity, precision, ROC/AUC three ways, lift by decile, cost-based threshold | [12](../notes/12-metrics-and-validation.md) |
| 08 | [imbalanced_data](08_imbalanced_data.py) | ch. 5 | undersampling, oversampling, SMOTE by hand, class weights, probability inflation | [class imbalance](../notes/class-imbalance.md) |
| 09 | [knn_and_distances](09_knn_and_distances.py) | ch. 6 | scaling, choosing K, Euclidean / Manhattan / Mahalanobis, KNN as a feature engine | [05](../notes/05-knn.md) |
| 10 | [trees_bagging_random_forest](10_trees_bagging_random_forest.py) | ch. 6 | Gini/entropy split by hand, depth vs CV, bagging, random forest, OOB, impurity vs permutation importance | [08](../notes/08-decision-trees.md), [09](../notes/09-ensembles.md) |
| 11 | [boosting](11_boosting.py) | ch. 6 | AdaBoost by hand, gradient boosting by hand vs sklearn, regularization knobs | [09](../notes/09-ensembles.md) |
| 12 | [pca](12_pca.py) | ch. 7 | PCA via covariance eigenvectors, SVD and sklearn; explained variance; loadings; effect of scaling | [11](../notes/11-anomaly-and-pca.md) |
| 13 | [clustering](13_clustering.py) | ch. 7 | K-means elbow and silhouette, linkage comparison, Gaussian mixtures by BIC, Gower distance | [10](../notes/10-clustering.md), [16](../notes/16-model-based-clustering-and-mixed-data.md) |
| 14 | [bias_variance_and_resampling](14_bias_variance_and_resampling.py) | ch. 2, 3, 6 | bias²/variance by simulation, bootstrap CI for AUC, target shuffling | [overfitting](../notes/overfitting-underfitting.md), [12](../notes/12-metrics-and-validation.md) |

| 15 | [eda_for_features](15_eda_for_features.py) | ch. 1, 2 | robust location and spread, three outlier rules, QQ-plot as a number, log transform effect, correlation traps, 2-D bins, contingency table | [EDA note](../docs/book_notes/practical_statistics_for_data_scientists/01-eda-for-features.md) |
| 16 | [sampling_leakage_experiments](16_sampling_leakage_experiments.py) | ch. 2, 3 | selection-before-CV leakage, grouped leakage, selection bias, CLT and standard error, bootstrap median, A/B z-test vs permutation, multiple testing, power, Thompson-sampling bandit | [sampling note](../docs/book_notes/practical_statistics_for_data_scientists/02-sampling-leakage-and-experiments.md) |
| 17 | [weighted_robust_factor_regression](17_weighted_robust_factor_regression.py) | ch. 4 | weighted least squares, Huber regression, HC3 robust SEs, reference vs deviation coding, many-level factor consolidation, interactions, collinearity vs prediction | [14](../notes/14-regression-inference-and-diagnostics.md) |
| 18 | [tree_pruning_and_boosting_details](18_tree_pruning_and_boosting_details.py) | ch. 6 | cost-complexity pruning path, leaf-size limits, no extrapolation, bagging vs boosting RMSE, XGBoost-style random search with early stopping | [08](../notes/08-decision-trees.md), [09](../notes/09-ensembles.md) |
| 19 | [calibration_rare_class_and_uplift](19_calibration_rare_class_and_uplift.py) | ch. 3, 5 | ROC-AUC vs PR-AUC, prior correction after undersampling, isotonic calibration, cost-based cutoff, T-learner uplift | [class imbalance](../notes/class-imbalance.md), [12](../notes/12-metrics-and-validation.md) |
| 20 | [worked_examples](20_worked_examples.py) | ch. 4–7 | the hand calculations in the worked-examples page, asserted against scikit-learn | [WORKED_EXAMPLES](../docs/WORKED_EXAMPLES.md) |
| 21 | [krish_reference_worked_examples](21_krish_reference_worked_examples.py) | reference course | gradient descent by hand, play-tennis information gain, regression-tree variance reduction, one AdaBoost round, XGBoost similarity and gain, silhouette, isolation-forest score, SVM margins, PCA projection variance, correlation filter and class weights | notes 02–04, 07–11 |
| 22 | [interview_qa_2020_checks](22_interview_qa_2020_checks.py) | 2020 interview compilation | entropy, imbalance vs accuracy, AUROC as ranking, bias-variance vs degree, learning curves, distances, Box-Cox, association rules, item-based collaborative filtering, forest size vs depth, ridge vs lasso, GD variants | [2020 interview Q&A](../interview/interview_qa_2020_pdf.md) |
| 23 | [from_scratch_ml_checks](23_from_scratch_ml_checks.py) | interview coding | gradient descent for linear and ridge regression, logistic GD, Gini/entropy stump, K-means, KNN, stable softmax and cross-entropy, precision/recall/F1, ROC-AUC, bootstrap CI, ECE | [from-scratch coding](../interview_coding_from_scratch.md) |
| 24 | [feature_engineering_pipeline](24_feature_engineering_pipeline.py) | feature engineering | leakage-free `ColumnTransformer` + `Pipeline` on mixed numeric, categorical and text features, missing indicators, naive vs out-of-fold target encoding, `TimeSeriesSplit` | [feature engineering](../notes/feature-engineering.md) |

Run them all:

```bash
for f in code/[0-9]*.py; do echo "== $f"; python "$f"; done
```

Every script starts with two comment lines: `# Demonstrates:` (what it shows) and `# Note:` (the note it belongs to).

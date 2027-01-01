# Interview Q&A master index

One searchable map of every interview bank in [interview/](interview/), plus **35 canonical short answers** for the questions that come up most often. The existing banks are unchanged and stay available for drilling; this page only points into them.

**Tags:** [Conceptual] idea or definition · [Numerical] compute or interpret a number · [Coding] write code · [Case] open-ended scenario, debugging or design.

Related drill pages: [interview gotchas](INTERVIEW_GOTCHAS.md) · [from-scratch coding](interview_coding_from_scratch.md) · [30-minute mock interviews](mock_interviews_30min.md) · [glossary](GLOSSARY.md) · [visual diagrams](VISUAL_DIAGRAMS.md).

## Contents

- [The 11 Q&A banks at a glance](#the-11-qa-banks-at-a-glance)
- [Topic map](#topic-map)
- [Canonical short answers (35)](#canonical-short-answers-35)

## The 11 Q&A banks at a glance

| # | Bank | Questions | Main tags | Best for |
|---|---|---|---|---|
| 1 | [questions.md](interview/questions.md) | 93 answered, by module | [Conceptual] [Case] | quick module-by-module recall |
| 2 | [coding_questions.md](interview/coding_questions.md) | 9 implementations | [Coding] | NumPy primitives (softmax, Gini stump, logistic GD) |
| 3 | [codebasics_questions.md](interview/codebasics_questions.md) | 34 questions only | [Conceptual] [Case] | self-testing before reading answers |
| 4 | [codebasics_interview_qa_answers.md](interview/codebasics_interview_qa_answers.md) | 34 answered + 12 Spot-the-Bug | [Conceptual] [Case] | beginner to advanced answers with gotchas |
| 5 | [book_ml_questions.md](interview/book_ml_questions.md) | 88 answered | [Conceptual] [Numerical] [Case] | book curriculum, math quick-fire |
| 6 | [book_ml_questions_round2.md](interview/book_ml_questions_round2.md) | 116 answered + 100 flashcards | [Conceptual] [Numerical] [Coding] [Case] | deeper details and rapid flashcards |
| 7 | [statistics_interview_qa.md](interview/statistics_interview_qa.md) | 40 answered | [Conceptual] [Numerical] | stats behind ML: tests, CIs, A/B, Bayes |
| 8 | [ml_interview_qa_advanced.md](interview/ml_interview_qa_advanced.md) | 38 answered | [Conceptual] [Case] | leakage, calibration, feature selection, drift |
| 9 | [case_study_interview_qa.md](interview/case_study_interview_qa.md) | 12 cases + 8 Spot-the-Bug + 13 portfolio-review questions | [Case] | product and debugging scenarios |
| 10 | [interview_qa_2020_pdf.md](interview/interview_qa_2020_pdf.md) | 54 answered | [Conceptual] [Numerical] [Coding] [Case] | recommenders, association rules, deployment |
| 11 | [interview_qa_100_pdf.md](interview/interview_qa_100_pdf.md) | 38 answered | [Conceptual] [Case] | learning theory, probabilistic models, neural-network basics, sequences |

Total across the banks: **535 answered questions**, plus 34 question-only items (bank 3 repeats the questions answered in bank 4), 100 flashcards and 20 Spot-the-Bug scenarios.

Two more practice sets live outside `interview/`: [from-scratch coding (10 problems)](interview_coding_from_scratch.md) [Coding] and [30-minute mock interviews (4 sets)](mock_interviews_30min.md).

## Topic map

### Foundations and learning setups

| Bank | Section | Count | Tags |
|---|---|---|---|
| questions.md | [01 Landscape](interview/questions.md#01-landscape) | 5 | [Conceptual] |
| codebasics answers | [B1–B4 beginner](interview/codebasics_interview_qa_answers.md#beginner) | 4 | [Conceptual] |
| 2020 compilation | [Foundations and learning setups](interview/interview_qa_2020_pdf.md#foundations-and-learning-setups) (P1–P6) | 6 | [Conceptual] |
| 100-question compilation | [Foundations and learning theory](interview/interview_qa_100_pdf.md#foundations-and-learning-theory) (H1–H9) | 9 | [Conceptual] |
| 100-question compilation | [Sequence learning](interview/interview_qa_100_pdf.md#sequence-learning) (H33–H36) | 4 | [Conceptual] |
| 100-question compilation | [Promoted from the coverage map](interview/interview_qa_100_pdf.md#promoted-from-the-coverage-map) (H37–H38) | 2 | [Conceptual] |

### Data preparation, features and leakage

| Bank | Section | Count | Tags |
|---|---|---|---|
| codebasics answers | [B5 pre-processing](interview/codebasics_interview_qa_answers.md#b5-steps-in-data-pre-processing), [B7 scaling](interview/codebasics_interview_qa_answers.md#b7-why-is-feature-scaling-important), [I5 encoding](interview/codebasics_interview_qa_answers.md#i5-encoding-nominal-vs-ordinal-categorical-variables) | 3 | [Conceptual] |
| advanced round | [Data preparation and leakage](interview/ml_interview_qa_advanced.md#data-preparation-and-leakage) (M1–M8) | 8 | [Conceptual] |
| 2020 compilation | [Data preparation and features](interview/interview_qa_2020_pdf.md#data-preparation-and-features) (P7–P14) | 8 | [Conceptual] |
| round 2 | [EDA and distributions](interview/book_ml_questions_round2.md#eda-and-distributions) | 14 | [Conceptual] [Numerical] |
| round 2 | [Sampling, leakage and experiments](interview/book_ml_questions_round2.md#sampling-leakage-and-experiments) | 18 | [Conceptual] [Case] |
| book round 1 | [Ch 1 to 3 foundations](interview/book_ml_questions.md#ch-1-to-3-foundations-used-in-ml) | 8 | [Conceptual] |
| new note | [Feature engineering](notes/feature-engineering.md) | study note | [Conceptual] [Coding] |

### Regression, optimisation and regularisation

| Bank | Section | Count | Tags |
|---|---|---|---|
| questions.md | [02 Linear regression](interview/questions.md#02-linear-regression) | 9 | [Conceptual] |
| questions.md | [Gradient descent basics](interview/questions.md#gradient-descent-basics) | 4 | [Conceptual] [Numerical] |
| questions.md | [03 Regularization](interview/questions.md#03-regularization) | 5 | [Conceptual] |
| book round 1 | [Ch 4 Regression and prediction](interview/book_ml_questions.md#ch-4-regression-and-prediction) | 16 | [Conceptual] [Numerical] |
| round 2 | [Regression details](interview/book_ml_questions_round2.md#regression-details) | 16 | [Conceptual] [Numerical] |
| 2020 compilation | [Regression and optimisation](interview/interview_qa_2020_pdf.md#regression-and-optimisation) (P15–P19) | 5 | [Conceptual] |
| codebasics answers | [I3 gradient descent](interview/codebasics_interview_qa_answers.md#i3-best-fit-line-in-linear-regression-with-gradient-descent), [I4 MSE vs MAE](interview/codebasics_interview_qa_answers.md#i4-why-is-mse-preferred-over-mae-in-linear-regression), [I6 correlated predictors](interview/codebasics_interview_qa_answers.md#i6-two-independent-variables-are-highly-correlated) | 3 | [Conceptual] [Numerical] |

### Classification algorithms

| Bank | Section | Count | Tags |
|---|---|---|---|
| questions.md | [04 Logistic](interview/questions.md#04-logistic-regression), [05 KNN](interview/questions.md#05-knn), [06 Naive Bayes](interview/questions.md#06-naive-bayes), [07 SVM](interview/questions.md#07-svm) | 25 | [Conceptual] |
| book round 1 | [Ch 5 Classification](interview/book_ml_questions.md#ch-5-classification) | 16 | [Conceptual] [Numerical] |
| 2020 compilation | [Classification algorithms](interview/interview_qa_2020_pdf.md#classification-algorithms) (P20–P26) | 7 | [Conceptual] [Case] |
| codebasics answers | [B12 SVM](interview/codebasics_interview_qa_answers.md#b12-purpose-of-svm), [I10 kernel](interview/codebasics_interview_qa_answers.md#i10-what-is-a-kernel-in-svm), [A1 MSE for logistic](interview/codebasics_interview_qa_answers.md#a1-mse-as-the-cost-function-for-logistic-regression) | 3 | [Conceptual] |
| advanced round | [Algorithms in depth](interview/ml_interview_qa_advanced.md#algorithms-in-depth) (M9–M18) | 10 | [Conceptual] |
| 100-question compilation | [Neural networks and probabilistic models](interview/interview_qa_100_pdf.md#neural-networks-and-probabilistic-models) (H27–H32) | 6 | [Conceptual] |

### Trees and ensembles

| Bank | Section | Count | Tags |
|---|---|---|---|
| questions.md | [08 Decision trees](interview/questions.md#08-decision-trees), [09 Ensembles](interview/questions.md#09-ensembles) | 14 | [Conceptual] |
| book round 1 | [Ch 6 Statistical machine learning](interview/book_ml_questions.md#ch-6-statistical-machine-learning) | 16 | [Conceptual] |
| round 2 | [KNN, trees and ensembles](interview/book_ml_questions_round2.md#knn-trees-and-ensembles) | 18 | [Conceptual] [Numerical] |
| 2020 compilation | [Ensembles and trees](interview/interview_qa_2020_pdf.md#ensembles-and-trees) (P27–P30) | 4 | [Conceptual] [Case] |
| codebasics answers | [A2 overfitting tree and ensembles](interview/codebasics_interview_qa_answers.md#a2-overfitting-decision-tree-ensembles-and-feature-importance) | 1 | [Conceptual] |

### Metrics, validation, imbalance and calibration

| Bank | Section | Count | Tags |
|---|---|---|---|
| questions.md | [12 Metrics and validation](interview/questions.md#12-metrics-and-validation) | 13 | [Conceptual] |
| questions.md | [Class imbalance (SMOTE)](interview/questions.md#class-imbalance-smote) | 5 | [Conceptual] |
| round 2 | [Classification, metrics and imbalance](interview/book_ml_questions_round2.md#classification-metrics-and-imbalance) | 16 | [Conceptual] [Numerical] |
| advanced round | [Validation, tuning and metrics](interview/ml_interview_qa_advanced.md#validation-tuning-and-metrics) (M25–M34) | 10 | [Conceptual] [Numerical] |
| 2020 compilation | [Evaluation and validation](interview/interview_qa_2020_pdf.md#evaluation-and-validation) (P38–P43) | 6 | [Conceptual] |
| codebasics answers | [B10 confusion matrix](interview/codebasics_interview_qa_answers.md#b10-purpose-of-a-confusion-matrix), [B13 F1](interview/codebasics_interview_qa_answers.md#b13-purpose-of-the-f1-score), [I9 fraud 99% accuracy](interview/codebasics_interview_qa_answers.md#i9-fraud-detection-with-1-fraud-and-99-accuracy), [I11 false negatives](interview/codebasics_interview_qa_answers.md#i11-cancer-detection-with-false-negatives) | 4 | [Conceptual] [Case] |
| new note | [Calibration, cost-sensitive thresholds, multi-label](notes/21-calibration-cost-multilabel-classical-vs-dl.md) | study note | [Conceptual] [Numerical] |

### Unsupervised learning

| Bank | Section | Count | Tags |
|---|---|---|---|
| questions.md | [10 Clustering](interview/questions.md#10-clustering), [11 Anomaly detection and PCA](interview/questions.md#11-anomaly-detection-and-pca) | 14 | [Conceptual] |
| book round 1 | [Ch 7 Unsupervised learning](interview/book_ml_questions.md#ch-7-unsupervised-learning) | 12 | [Conceptual] |
| round 2 | [Unsupervised details](interview/book_ml_questions_round2.md#unsupervised-details) | 10 | [Conceptual] |
| advanced round | [Dimensionality reduction and feature selection](interview/ml_interview_qa_advanced.md#dimensionality-reduction-and-feature-selection) (M19–M24), [Unsupervised evaluation](interview/ml_interview_qa_advanced.md#unsupervised-evaluation-and-production) (M35–M38) | 10 | [Conceptual] |
| 2020 compilation | [Unsupervised and association rules](interview/interview_qa_2020_pdf.md#unsupervised-learning-and-association-rules) (P31–P33), [Recommenders](interview/interview_qa_2020_pdf.md#recommender-systems) (P34–P37) | 7 | [Conceptual] [Case] |
| codebasics answers | [A5 K-means](interview/codebasics_interview_qa_answers.md#a5-choosing-k-for-k-means-limitations-and-evaluation), [A6 DBSCAN](interview/codebasics_interview_qa_answers.md#a6-how-dbscan-overcomes-k-means-limitations) | 2 | [Conceptual] [Case] |

### Statistics for ML

| Bank | Section | Count | Tags |
|---|---|---|---|
| statistics Q&A | [Descriptive statistics](interview/statistics_interview_qa.md#descriptive-statistics-and-distributions) (ST1–ST10) | 10 | [Conceptual] [Numerical] |
| statistics Q&A | [Sampling and confidence intervals](interview/statistics_interview_qa.md#sampling-estimation-and-confidence-intervals) (ST11–ST18) | 8 | [Conceptual] [Numerical] |
| statistics Q&A | [Hypothesis testing](interview/statistics_interview_qa.md#hypothesis-testing) (ST19–ST28) | 10 | [Conceptual] [Numerical] |
| statistics Q&A | [A/B testing](interview/statistics_interview_qa.md#ab-testing-and-experiments) (ST29–ST34) | 6 | [Conceptual] [Case] |
| statistics Q&A | [Probability, Bayes, MLE and MAP](interview/statistics_interview_qa.md#probability-bayes-mle-and-map) (ST35–ST40) | 6 | [Conceptual] [Numerical] |
| book round 1 | [Math quick-fire](interview/book_ml_questions.md#math-quick-fire) | 12 | [Numerical] |
| 100-question compilation | [Data, mathematics and probability](interview/interview_qa_100_pdf.md#data-mathematics-and-probability) (H10–H16) | 7 | [Conceptual] |

### Coding

| Bank | Section | Count | Tags |
|---|---|---|---|
| coding questions | [all 9 implementations](interview/coding_questions.md#ml-coding-interview-questions) | 9 | [Coding] |
| round 2 | [Short coding questions](interview/book_ml_questions_round2.md#short-coding-questions) (C1–C10) | 10 | [Coding] |
| from-scratch set | [10 classic ML implementations](interview_coding_from_scratch.md) | 10 | [Coding] [Numerical] |
| 2020 compilation | [P52 Euclidean distance](interview/interview_qa_2020_pdf.md#p52-euclidean-distance-in-python), [P53 FizzBuzz](interview/interview_qa_2020_pdf.md#p53-fizzbuzz-from-1-to-50) | 2 | [Coding] |

### Cases, debugging, deployment and production

| Bank | Section | Count | Tags |
|---|---|---|---|
| case studies | [Case questions](interview/case_study_interview_qa.md#case-questions) (C1–C12) | 12 | [Case] |
| case studies | [Spot the Bug S13–S20](interview/case_study_interview_qa.md#spot-the-bug--continued) | 8 | [Case] [Coding] |
| case studies | [Portfolio Project Review](interview/case_study_interview_qa.md#portfolio-project-review--questions-interviewers-ask-about-your-own-projects) (P1–P13) | 13 | [Case] |
| codebasics answers | [Spot the Bug S1–S12](interview/codebasics_interview_qa_answers.md#spot-the-bug--debugging-scenarios) | 12 | [Case] [Coding] |
| questions.md | [Practical case-study patterns](interview/questions.md#practical-case-study-patterns) | 6 | [Case] |
| book round 1 | [Scenario questions](interview/book_ml_questions.md#scenario-questions) | 8 | [Case] |
| round 2 | [Applied scenarios](interview/book_ml_questions_round2.md#applied-scenarios) | 14 | [Case] |
| 2020 compilation | [Deployment, scale and maintenance](interview/interview_qa_2020_pdf.md#deployment-scale-and-maintenance) (P44–P48) | 5 | [Case] |
| codebasics answers | [A7–A10 serving, orchestration, drift](interview/codebasics_interview_qa_answers.md#advanced) | 4 | [Case] |
| gotchas | [Interview gotchas](INTERVIEW_GOTCHAS.md) | 6 trap groups | [Case] [Conceptual] |
| 100-question compilation | [Models, training and evaluation](interview/interview_qa_100_pdf.md#models-training-and-evaluation) (H17–H26) | 10 | [Case] [Conceptual] |

## Canonical short answers (35)

Crisp 30–60 second answers. Each gives the core idea, the key formula or rule, and the caveat an interviewer listens for. Follow the links for the longer treatment.

### 1. Bias–variance tradeoff [Conceptual]

Expected test error splits into bias² (error from wrong assumptions), variance (sensitivity to the particular training sample) and irreducible noise: $\mathbb{E}[(y-\hat f)^2] = \text{Bias}^2 + \text{Var} + \sigma^2$. Simple models have high bias and low variance; flexible models the reverse. Pick complexity by validation error, not training error. See [overfitting and underfitting](notes/overfitting-underfitting.md) and [gotchas](INTERVIEW_GOTCHAS.md#5-overfitting-vs-underfitting-signals).

### 2. Overfitting vs underfitting: how do you tell? [Conceptual]

Underfitting: high training error and high validation error. Overfitting: low training error but a large gap to validation error. Learning curves separate them: both curves high and flat means bias; a wide gap that narrows with more data means variance. Fixes for variance: more data, regularisation, simpler model, bagging. Fixes for bias: better features, more flexible model, less regularisation.

### 3. What is data leakage? [Conceptual]

Information reaches training that would not be available at prediction time, or the test set influences fitting. Forms: target leakage (a feature recorded after the outcome), train–test contamination (scaler, imputer, encoder or feature selection fitted on all rows), and temporal leakage (future rows inform past predictions). Symptom: great validation scores, poor production results. Fix: split first and put every learned preprocessing step inside a `Pipeline`. See [gotchas](INTERVIEW_GOTCHAS.md#1-data-leakage).

### 4. Train, validation and test sets [Conceptual]

Training fits parameters, validation (or cross-validation) chooses models and hyperparameters, and the test set is touched once at the end for an honest estimate. Typical splits are 60/20/20 or 80/20 with cross-validation on the training part. Tuning on the test set turns it into a second validation set and makes the final number optimistic.

### 5. Cross-validation and its variants [Conceptual]

K-fold trains on $K-1$ folds and validates on the held-out fold, rotating so every row is validated once; the average is less noisy than one split. Use stratified K-fold for imbalanced classes, grouped K-fold when rows share an entity (same patient or customer), and time-series / walk-forward splits for ordered data. Never shuffle time series.

### 6. L1 vs L2 regularisation [Conceptual]

Ridge (L2) adds $\lambda\sum_j w_j^2$ and shrinks weights smoothly toward zero without setting them exactly to zero; it shares weight among correlated features. Lasso (L1) adds $\lambda\sum_j |w_j|$ and can drive weights to exactly zero, so it selects features, but it picks one of a correlated group arbitrarily. Elastic Net combines both. Always scale features first because the penalty depends on coefficient size. See [regularisation](notes/03-regularization.md).

### 7. Why scale features? [Conceptual]

Distance-based (KNN), margin-based (SVM), gradient-based and penalised models treat a feature measured in thousands as more important than one measured in units. Trees and tree ensembles split one feature at a time and are scale-invariant. Fit the scaler on training data only.

### 8. Gradient descent [Conceptual]

Iteratively move parameters opposite the gradient of the loss: $w \leftarrow w - \eta \nabla L(w)$. Batch uses all rows, stochastic uses one, mini-batch uses a small batch. Too large a learning rate $\eta$ diverges or oscillates; too small converges slowly. Convex losses (linear and logistic regression) have one minimum; feature scaling makes the loss surface better conditioned. See [coding problem 1](interview_coding_from_scratch.md#1-gradient-descent-for-linear-regression).

### 9. Linear regression assumptions [Conceptual]

Linearity in the parameters, independent errors, constant error variance (homoscedasticity), and for inference roughly normal errors. Check residual plots for curvature or funnels, leverage and Cook's distance for influential points, and VIF for multicollinearity. Prediction can tolerate violations that inference cannot. See [regression diagnostics](notes/14-regression-inference-and-diagnostics.md).

### 10. $R^2$ and adjusted $R^2$ [Numerical]

$R^2 = 1 - \frac{\sum (y_i - \hat y_i)^2}{\sum (y_i - \bar y)^2}$ is the fraction of variance explained versus predicting the mean. It never decreases when you add predictors, even useless ones. Adjusted $R^2 = 1 - (1-R^2)\frac{n-1}{n-p-1}$ penalises extra predictors. On test data $R^2$ can be negative.

### 11. MSE vs MAE [Conceptual]

MSE $= \frac1n\sum (y_i-\hat y_i)^2$ penalises large errors heavily and is smooth, so it is the usual training loss; it estimates the conditional mean. MAE is in the target's units, robust to outliers, and estimates the conditional median. Report both, plus RMSE when you want MSE in the target's units.

### 12. Logistic regression: why log loss, and how are coefficients read? [Conceptual]

Logistic regression models log-odds as linear: $\log\frac{p}{1-p} = w^\top x + b$, with $p = \sigma(w^\top x + b)$. Log loss is the negative log-likelihood; using MSE with a sigmoid gives a non-convex loss with flat gradients. $e^{w_j}$ is the odds ratio for a one-unit increase in $x_j$, holding other features fixed. See [logistic regression](notes/04-logistic-regression.md).

### 13. Precision, recall and F1 [Numerical]

Precision $= \frac{TP}{TP+FP}$ (of the predicted positives, how many are right). Recall $= \frac{TP}{TP+FN}$ (of the actual positives, how many were found). $F1 = \frac{2PR}{P+R}$ is their harmonic mean. Favour precision when false alarms are costly (spam) and recall when misses are costly (cancer screening, fraud). See [coding problem 8](interview_coding_from_scratch.md#8-precision-recall-f1-and-roc-auc).

### 14. Why is accuracy misleading on imbalanced data? [Case]

With 1% positives, always predicting "negative" gives 99% accuracy and finds nothing. Use precision, recall, F1, PR-AUC, balanced accuracy or MCC, and look at the confusion matrix. Compare against the majority-class baseline. See [class imbalance](notes/class-imbalance.md).

### 15. ROC-AUC vs PR-AUC [Conceptual]

ROC-AUC is the probability that a random positive is scored above a random negative; it is threshold-free and insensitive to class balance, which can make it look good when positives are rare. PR-AUC focuses on the positive class and drops when false positives swamp true positives, so it is preferred for rare events. The PR baseline equals the positive prevalence.

### 16. How do you choose a classification threshold? [Numerical]

The default 0.5 is rarely optimal. Choose the threshold on validation predictions that minimises expected cost, $C_{FP}\cdot FP + C_{FN}\cdot FN$, or meets a precision/recall target. With calibrated probabilities and costs that depend only on the error type, $t^* = \frac{C_{FP}}{C_{FP}+C_{FN}}$. Never tune the threshold on the test set. See [note 21](notes/21-calibration-cost-multilabel-classical-vs-dl.md#2-cost-sensitive-learning-and-threshold-tuning).

### 17. Handling imbalanced data [Conceptual]

Start with the right metric and threshold. Then try class weights (`class_weight='balanced'`), which change the loss without inventing rows. Resampling (undersampling, oversampling, SMOTE) must happen inside each training fold only; SMOTE before the split leaks synthetic neighbours into validation. Resampling shifts predicted probabilities, so recalibrate if probabilities are used.

### 18. Bagging vs boosting [Conceptual]

Bagging trains deep, low-bias trees independently on bootstrap samples and averages them, which reduces variance (random forest also samples features per split to decorrelate trees). Boosting trains shallow trees sequentially, each correcting the current ensemble's errors, which reduces bias. Bagging is robust and parallel; boosting is usually more accurate on tabular data but more sensitive to noise and hyperparameters. See [ensembles](notes/09-ensembles.md).

### 19. Why do decision trees overfit, and how do you stop it? [Conceptual]

An unpruned tree can keep splitting until leaves are pure, memorising noise. Control it with `max_depth`, `min_samples_leaf`, `min_samples_split`, or cost-complexity pruning (`ccp_alpha`) chosen by cross-validation, or use an ensemble. See [decision trees](notes/08-decision-trees.md).

### 20. Gini vs entropy [Numerical]

Gini $= 1 - \sum_k p_k^2$; entropy $= -\sum_k p_k \log_2 p_k$. Both are 0 for a pure node and maximal for an even mix (binary: Gini 0.5, entropy 1). A split is scored by the weighted child impurity, and the split with the largest impurity drop wins. They usually pick similar splits; Gini avoids the logarithm. See [coding problem 4](interview_coding_from_scratch.md#4-decision-stump-best-split-by-gini-and-entropy).

### 21. Random forest feature importance pitfalls [Conceptual]

Default impurity importance (MDI) is computed on training data and favours high-cardinality or continuous features, which have more candidate split points. Correlated features split importance between them. Prefer permutation importance on held-out data, and use SHAP for per-prediction explanations. Importance is not causation. See [gotchas](INTERVIEW_GOTCHAS.md#4-misreading-feature-importance-p-values-and-coefficients).

### 22. KNN: choosing K and why scaling matters [Conceptual]

KNN predicts from the $K$ closest training rows, so features with large units dominate the distance unless scaled. Small $K$ gives low bias and high variance (noisy boundary); large $K$ smooths the boundary and raises bias. Choose $K$ by cross-validation. Prediction is slow on large data, and distances become less meaningful in high dimensions.

### 23. What is a kernel in SVM? [Conceptual]

A kernel computes the inner product in a higher-dimensional feature space without constructing it: $K(a,b) = \phi(a)^\top\phi(b)$. RBF $K(a,b) = \exp(-\gamma\lVert a-b\rVert^2)$ gives smooth nonlinear boundaries; `gamma` controls locality. Use linear kernels for high-dimensional sparse data such as text. Scale features. See [SVM](notes/07-svm.md#kernels).

### 24. Naive Bayes: what is "naive"? [Conceptual]

It applies Bayes' rule and assumes features are conditionally independent given the class: $P(c\mid x) \propto P(c)\prod_j P(x_j\mid c)$. The assumption is usually false, yet the classifier works well for text because ranking classes needs less than accurate probabilities. Laplace smoothing avoids zero probabilities for unseen values. Variants: Gaussian, multinomial, Bernoulli.

### 25. K-means: how it works and how to choose K [Conceptual]

Assign each point to the nearest centroid, move each centroid to the mean of its points, and repeat until stable; it minimises within-cluster sum of squares. Choose $K$ with the elbow of inertia and the silhouette score, and check business usefulness. It assumes roughly spherical, similar-size clusters, is sensitive to scale and outliers, and depends on initialisation (use k-means++ and several restarts). See [clustering](notes/10-clustering.md).

### 26. PCA in brief [Conceptual]

PCA finds orthogonal directions of maximum variance: eigenvectors of the covariance matrix, or the SVD of the centred data. Keep enough components to explain a chosen share of variance (for example 90–95%). Standardise when units differ. PCA is unsupervised and linear; components are harder to interpret than original features. Fit it on training data only. See [PCA](notes/11-anomaly-and-pca.md).

### 27. Generative vs discriminative models [Conceptual]

Discriminative models learn $P(y\mid x)$ or a decision boundary directly (logistic regression, SVM, trees). Generative models learn $P(x\mid y)$ and $P(y)$ and use Bayes' rule (naive Bayes, LDA/QDA). Generative models can be more sample-efficient when their assumptions hold and can model inputs; discriminative models are usually more accurate with enough data.

### 28. Parametric vs non-parametric models [Conceptual]

Parametric models have a fixed number of parameters regardless of data size (linear and logistic regression, naive Bayes). Non-parametric models grow in complexity with the data (KNN, decision trees, kernel SVM). Parametric models are faster and need less data but can underfit; non-parametric models are flexible but need more data and can overfit.

### 29. One-hot vs ordinal vs target encoding [Conceptual]

One-hot for nominal categories with modest cardinality. Ordinal encoding only when categories have a real order (low < medium < high), or for tree models that can split on the codes. Target encoding replaces a category with a smoothed mean target and suits high-cardinality features, but it leaks unless computed out-of-fold with smoothing. See [feature engineering](notes/feature-engineering.md#1-target-encoding-frequency-encoding-and-their-leakage-risks).

### 30. Missing data: MCAR, MAR, MNAR [Conceptual]

MCAR: missingness unrelated to anything; complete-case analysis is unbiased but wasteful. MAR: missingness depends on observed columns; imputation using those columns is reasonable. MNAR: missingness depends on the missing value itself; imputation is biased, so add a missing-indicator column and investigate the cause. Fit imputers on training data only. See [feature engineering](notes/feature-engineering.md#3-missing-value-indicators).

### 31. Multicollinearity and VIF [Numerical]

Correlated predictors make coefficient estimates unstable with large standard errors, so signs and magnitudes can flip, even though predictions may be fine. $\text{VIF}_j = \frac{1}{1-R_j^2}$, where $R_j^2$ comes from regressing feature $j$ on the others; VIF above about 5–10 signals trouble. Fixes: drop or combine features, use ridge, or use PCA. See [diagnostics](notes/14-regression-inference-and-diagnostics.md).

### 32. p-values of regression coefficients [Conceptual]

A coefficient p-value tests whether that coefficient is zero given the other variables in the model and the model assumptions. It is not the probability that the null is true, not a measure of effect size or importance, and not comparable across features on different scales. With many predictors some will be "significant" by chance, and collinearity inflates p-values.

### 33. Probability calibration [Conceptual]

A calibrated model's predicted probabilities match observed frequencies: among cases scored 0.8, about 80% are positive. Check a reliability diagram and ECE or the Brier score. Random forests and boosted trees are often miscalibrated; SVMs do not output probabilities directly. Fix with Platt scaling (sigmoid, small data) or isotonic regression (more data), fitted on held-out predictions. See [note 21](notes/21-calibration-cost-multilabel-classical-vs-dl.md#1-calibration).

### 34. Hyperparameter tuning without fooling yourself [Conceptual]

Tune with cross-validation on the training data. Grid search is exhaustive but grows exponentially; random search covers more values of the important parameters for the same budget; Bayesian optimisation models past trials. Use nested CV when you need an unbiased score of the whole tuning procedure. Evaluate once on the untouched test set.

### 35. When does classical ML beat deep learning? [Case]

On small-to-medium tabular data, gradient-boosted trees usually match or beat neural networks with less tuning and compute. Classical models train fast, run cheaply at low latency, and are easier to explain and debug. Deep learning wins on unstructured data (images, audio, text, sequences) and very large datasets, or when learned representations matter. See [note 21](notes/21-calibration-cost-multilabel-classical-vs-dl.md#4-when-classical-ml-still-wins-over-deep-learning).

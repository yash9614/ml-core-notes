# Glossary (A–Z quick reference)

Short one-line definitions of 99 machine learning terms, each linked to the note or page where it is explained. For the longer book-based glossary with 144 terms, see [docs/ML_GLOSSARY.md](docs/ML_GLOSSARY.md); the two are complementary.

Also useful: [must-know concepts](docs/MUST_KNOW_CONCEPTS.md) · [master interview index](INTERVIEW_QA_MASTER_INDEX.md) · [interview gotchas](INTERVIEW_GOTCHAS.md).

| Term | Definition | Where |
|---|---|---|
| **Accuracy** | Share of predictions that are correct; misleading when classes are imbalanced. | [link](notes/12-metrics-and-validation.md#classification-metrics--intuition) |
| **AdaBoost** | Boosting that increases the weights of misclassified rows and weights each weak learner by its accuracy. | [link](notes/09-ensembles.md#adaboost) |
| **Adjusted R²** | R² penalised for the number of predictors. | [link](notes/14-regression-inference-and-diagnostics.md#model-selection) |
| **AUC-PR (PR-AUC)** | Area under the precision–recall curve; informative for rare positives, baseline equals prevalence. | [link](notes/class-imbalance.md#from-the-book-practical-statistics-for-data-scientists-ch-5) |
| **Bagging** | Training models on bootstrap samples and averaging them to reduce variance. | [link](notes/09-ensembles.md#bagging-and-random-forests) |
| **Bayesian network** | Directed acyclic graph representing variables and their conditional dependencies. | [link](interview/interview_qa_100_pdf.md#h31-what-is-a-bayesian-network-conceptual) |
| **Bias (model)** | Error from overly simple assumptions; high bias leads to underfitting. | [link](notes/overfitting-underfitting.md#intuition) |
| **Bias–variance tradeoff** | Reducing bias often increases variance; the best complexity minimises their combined test error. | [link](notes/overfitting-underfitting.md#intuition) |
| **Boosting** | Sequentially adding weak learners that correct the current ensemble's errors, reducing bias. | [link](notes/09-ensembles.md#boosting--intuition) |
| **Bootstrap** | Resampling rows with replacement to estimate the variability of a statistic or metric. | [link](docs/book_notes/practical_statistics_for_data_scientists/02-sampling-leakage-and-experiments.md#the-bootstrap) |
| **Brier score** | Mean squared error of predicted probabilities; combines calibration and discrimination. | [link](notes/21-calibration-cost-multilabel-classical-vs-dl.md#1-calibration) |
| **Calibration** | Agreement between predicted probabilities and observed frequencies. | [link](notes/21-calibration-cost-multilabel-classical-vs-dl.md#1-calibration) |
| **Class imbalance** | One class is much rarer than others, which distorts accuracy and training. | [link](notes/class-imbalance.md) |
| **Class weights** | Per-class loss multipliers that make errors on rare or costly classes more expensive. | [link](notes/class-imbalance.md#techniques-demonstrated-in-the-exercise) |
| **ColumnTransformer** | scikit-learn tool that applies different preprocessing to different column groups and concatenates the results. | [link](notes/feature-engineering.md#4-mixed-types-with-columntransformer-and-pipeline) |
| **Confusion matrix** | Table of true/false positives and negatives at a chosen threshold. | [link](notes/12-metrics-and-validation.md#classification-metrics--intuition) |
| **Cost-sensitive learning** | Training or thresholding that accounts for unequal costs of different errors. | [link](notes/21-calibration-cost-multilabel-classical-vs-dl.md#2-cost-sensitive-learning-and-threshold-tuning) |
| **Cross-entropy** | Loss equal to the negative log-likelihood of the true class. | [link](notes/13-coding-concepts.md#log-softmax-and-cross-entropy) |
| **Cross-validation** | Rotating held-out folds to estimate generalisation error. | [link](notes/12-metrics-and-validation.md#cross-validation--intuition) |
| **Curse of dimensionality** | In high dimensions distances become less informative and data becomes sparse. | [link](interview/ml_interview_qa_advanced.md#dimensionality-reduction-and-feature-selection) |
| **Data drift** | Change in the input feature distribution between training and production. | [link](notes/18-production-ml-and-monitoring.md#model-monitoring) |
| **Data leakage** | Information unavailable at prediction time, or from evaluation data, influences training. | [link](INTERVIEW_GOTCHAS.md#1-data-leakage) |
| **DBSCAN** | Density-based clustering that finds arbitrary shapes and labels sparse points as noise. | [link](notes/10-clustering.md#dbscan) |
| **Decision tree** | Model that recursively splits data on feature thresholds. | [link](notes/08-decision-trees.md) |
| **Early stopping** | Stopping iterative training when validation performance stops improving. | [link](notes/09-ensembles.md#gradient-boosting) |
| **ECE (expected calibration error)** | Bin-weighted average gap between confidence and accuracy. | [link](notes/21-calibration-cost-multilabel-classical-vs-dl.md#1-calibration) |
| **Eigenvector and eigenvalue** | Non-zero vector that a linear transformation only scales (possibly reversing it), and the factor by which it is scaled: $Av=\lambda v$. | [link](interview/interview_qa_100_pdf.md#h13-what-are-eigenvectors-and-eigenvalues-conceptual) |
| **Elastic Net** | Regularisation combining L1 and L2 penalties. | [link](notes/03-regularization.md#why-regularize) |
| **Embedding** | Learned dense vector representation of a category, word or item. | [link](notes/feature-engineering.md#5-embeddings-vs-one-hot-vs-ordinal-encoding) |
| **Entropy** | Impurity $-\sum_k p_k \log_2 p_k$; zero for a pure node. | [link](notes/08-decision-trees.md#split-criteria) |
| **Epoch** | One full pass through the training dataset. | [link](interview/interview_qa_100_pdf.md#h9-what-do-epoch-entropy-bias-and-variance-mean-conceptual) |
| **F1 score** | Harmonic mean of precision and recall. | [link](notes/12-metrics-and-validation.md#precision-recall-tradeoffs) |
| **Feature engineering** | Creating, transforming and encoding inputs so a model can use them. | [link](notes/feature-engineering.md) |
| **Feature importance (MDI)** | Mean decrease in impurity from a feature's splits; biased toward high-cardinality features. | [link](INTERVIEW_GOTCHAS.md#4-misreading-feature-importance-p-values-and-coefficients) |
| **Fourier transform** | Representation of a signal in terms of its frequency components. | [link](interview/interview_qa_100_pdf.md#h10-what-is-the-fourier-transform-and-how-is-it-used-in-machine-learning-conceptual) |
| **Frequency encoding** | Replacing a category by how often it occurs in the training data. | [link](notes/feature-engineering.md#1-target-encoding-frequency-encoding-and-their-leakage-risks) |
| **Genetic algorithm** | Population-based search using selection, crossover and mutation. | [link](interview/interview_qa_100_pdf.md#h6-what-is-a-genetic-algorithm-conceptual) |
| **Gini impurity** | Impurity $1 - \sum_k p_k^2$; zero for a pure node. | [link](notes/08-decision-trees.md#split-criteria) |
| **Gradient boosting** | Boosting that fits each new tree to the negative gradient of the loss. | [link](notes/09-ensembles.md#gradient-boosting) |
| **Gradient descent** | Iteratively updating parameters opposite the gradient of the loss. | [link](notes/02-linear-regression.md#how-the-weights-are-found) |
| **GroupKFold** | Cross-validation that keeps all rows of a group in the same fold. | [link](INTERVIEW_GOTCHAS.md#grouped-data-leakage) |
| **Hamming loss** | Fraction of labels predicted incorrectly across all rows and labels in multi-label problems. | [link](notes/21-calibration-cost-multilabel-classical-vs-dl.md#3-multi-output-and-multi-label-basics) |
| **Hierarchical clustering** | Building nested clusters by successively merging (or splitting) groups. | [link](notes/10-clustering.md#hierarchical) |
| **Hypothesis space** | Set of candidate functions from which a learning algorithm chooses a model. | [link](interview/interview_qa_100_pdf.md#h8-what-are-a-hypothesis-and-a-hypothesis-space-in-machine-learning-conceptual) |
| **ICA (independent component analysis)** | Finds statistically independent components underlying mixed observations. | [link](interview/interview_qa_100_pdf.md#h26-how-do-pca-kernel-pca-and-ica-differ-conceptual) |
| **Imputation** | Filling missing values with estimated values, fitted on training data only. | [link](notes/feature-engineering.md#3-missing-value-indicators) |
| **Incremental learning** | Updating a trained model as new data arrives without fully retraining it. | [link](interview/interview_qa_100_pdf.md#h21-what-is-incremental-learning-in-an-ensemble-conceptual) |
| **Information gain** | Drop in entropy produced by a split. | [link](notes/08-decision-trees.md#entropy-and-information-gain) |
| **Interaction term** | Product of two features that lets one feature's effect depend on the other. | [link](notes/feature-engineering.md#2-interaction-terms-and-polynomial-features) |
| **Isotonic regression** | Non-decreasing fit used to calibrate probabilities when enough calibration data exists. | [link](notes/21-calibration-cost-multilabel-classical-vs-dl.md#1-calibration) |
| **K-means** | Clustering that alternates assigning points to nearest centroids and recomputing centroids. | [link](notes/10-clustering.md#k-means) |
| **Kernel PCA** | Nonlinear PCA performed implicitly through a kernel. | [link](interview/interview_qa_100_pdf.md#h26-how-do-pca-kernel-pca-and-ica-differ-conceptual) |
| **Kernel trick** | Computing inner products in a higher-dimensional space without constructing it. | [link](notes/07-svm.md#kernels) |
| **KNN** | Predicting from the K closest training rows. | [link](notes/05-knn.md) |
| **Lasso (L1)** | Regression with an absolute-value penalty that can set coefficients to zero. | [link](notes/03-regularization.md#why-regularize) |
| **LDA (linear discriminant analysis)** | Classifier assuming normal classes with shared covariance, giving linear boundaries. | [link](notes/15-discriminant-analysis.md) |
| **Learning curve** | Training and validation error plotted against training set size. | [link](notes/overfitting-underfitting.md#visual-diagnosis) |
| **Log loss** | Binary cross-entropy; the negative log-likelihood for probabilistic classifiers. | [link](notes/04-logistic-regression.md#loss) |
| **Logistic regression** | Linear model of log-odds passed through a sigmoid to give class probabilities. | [link](notes/04-logistic-regression.md) |
| **MAR / MCAR / MNAR** | Missingness depending on observed data / on nothing / on the missing value itself. | [link](notes/feature-engineering.md#3-missing-value-indicators) |
| **Marginalisation** | Obtaining a marginal distribution by summing or integrating out other variables. | [link](interview/interview_qa_100_pdf.md#h14-what-is-marginalisation-conceptual) |
| **Missing indicator** | Binary column marking where a value was missing before imputation. | [link](notes/feature-engineering.md#3-missing-value-indicators) |
| **Multi-label classification** | Each row can belong to several labels at once. | [link](notes/21-calibration-cost-multilabel-classical-vs-dl.md#3-multi-output-and-multi-label-basics) |
| **Naive Bayes** | Bayes classifier assuming features are conditionally independent given the class. | [link](notes/06-naive-bayes.md) |
| **Nested cross-validation** | Inner CV tunes hyperparameters, outer CV estimates performance of the tuning procedure. | [link](interview/ml_interview_qa_advanced.md#validation-tuning-and-metrics) |
| **One-hot encoding** | One binary column per category. | [link](notes/feature-engineering.md#5-embeddings-vs-one-hot-vs-ordinal-encoding) |
| **Out-of-fold encoding** | Encoding each fold's categories using target statistics from the other folds to avoid leakage. | [link](notes/feature-engineering.md#1-target-encoding-frequency-encoding-and-their-leakage-risks) |
| **Overfitting** | Fitting noise in the training data, giving low training error but poor generalisation. | [link](notes/overfitting-underfitting.md) |
| **PAC learning** | Probably approximately correct learning: with high probability, learn a hypothesis with small error. | [link](interview/interview_qa_100_pdf.md#h25-what-is-pac-learning-conceptual) |
| **PCA** | Linear projection onto orthogonal directions of maximum variance. | [link](notes/11-anomaly-and-pca.md#pca--intuition) |
| **Perceptron** | Linear binary classifier that updates its weights after misclassified examples. | [link](interview/interview_qa_100_pdf.md#h27-what-is-a-perceptron-conceptual) |
| **Permutation importance** | Drop in held-out score when a feature's values are shuffled. | [link](notes/08-decision-trees.md#visualization-and-feature-importance) |
| **Pipeline** | scikit-learn object chaining preprocessing and a model so fitting happens on training folds only. | [link](notes/practical-workflow.md#industrial-relevance) |
| **Platt scaling** | Fitting a sigmoid (logistic regression) on model scores to calibrate probabilities. | [link](notes/21-calibration-cost-multilabel-classical-vs-dl.md#1-calibration) |
| **Precision** | Of predicted positives, the share that are truly positive. | [link](notes/12-metrics-and-validation.md#precision-recall-tradeoffs) |
| **Pruning** | Removing tree branches to reduce overfitting. | [link](notes/08-decision-trees.md#stopping-overfitting) |
| **QDA** | Discriminant analysis with a separate covariance per class, giving quadratic boundaries. | [link](notes/15-discriminant-analysis.md#the-probabilistic-view) |
| **R²** | Fraction of target variance explained relative to predicting the mean. | [link](notes/02-linear-regression.md#regression-metrics--quick-reminder) |
| **Random forest** | Bagging of trees that also samples features at each split to decorrelate trees. | [link](notes/09-ensembles.md#bagging-and-random-forests) |
| **Recall** | Of actual positives, the share that are found. | [link](notes/12-metrics-and-validation.md#precision-recall-tradeoffs) |
| **Regularisation** | Adding a penalty on model complexity to reduce overfitting. | [link](notes/03-regularization.md#why-regularize) |
| **Reliability diagram** | Plot of observed frequency against predicted probability by bin. | [link](notes/21-calibration-cost-multilabel-classical-vs-dl.md#1-calibration) |
| **Ridge (L2)** | Regression with a squared-coefficient penalty that shrinks coefficients toward zero. | [link](notes/03-regularization.md#why-regularize) |
| **RMSE** | Square root of mean squared error, in the target's units. | [link](notes/02-linear-regression.md#regression-metrics--quick-reminder) |
| **ROC-AUC** | Probability that a random positive is scored above a random negative. | [link](notes/12-metrics-and-validation.md#practical-pattern-compare-models-with-roc--example) |
| **SHAP** | Additive feature attributions for a prediction based on Shapley values. | [link](interview/ml_interview_qa_advanced.md#algorithms-in-depth) |
| **Silhouette score** | How similar a point is to its own cluster versus the nearest other cluster, from -1 to 1. | [link](notes/10-clustering.md#silhouette-score) |
| **SMOTE** | Creating synthetic minority examples by interpolating between neighbours; apply inside training folds only. | [link](notes/class-imbalance.md#techniques-demonstrated-in-the-exercise) |
| **Softmax** | Function turning a vector of logits into class probabilities that sum to 1. | [link](notes/13-coding-concepts.md#numerically-stable-softmax) |
| **Stratified split** | Split that preserves class proportions in each part. | [link](notes/12-metrics-and-validation.md#practical-pattern-hotel--k-fold-vs-stratified) |
| **SVM** | Classifier that maximises the margin between classes; kernels allow nonlinear boundaries. | [link](notes/07-svm.md) |
| **Target encoding** | Replacing a category by a smoothed mean target; must be out-of-fold to avoid leakage. | [link](notes/feature-engineering.md#1-target-encoding-frequency-encoding-and-their-leakage-risks) |
| **Threshold** | Probability cutoff that turns scores into class labels. | [link](notes/04-logistic-regression.md#threshold) |
| **TimeSeriesSplit** | Cross-validation where each validation fold comes after its training fold. | [link](notes/20-time-series-basics-for-ml.md#validation-the-most-important-part) |
| **Underfitting** | Model too simple to capture the pattern, with high error on training and validation data. | [link](notes/overfitting-underfitting.md) |
| **Vanishing gradient** | Gradients that shrink toward zero during backpropagation, slowing learning in early layers. | [link](interview/interview_qa_100_pdf.md#h29-what-is-the-vanishing-gradient-problem-conceptual) |
| **Variance (model)** | Sensitivity of a fitted model to the particular training sample; high variance leads to overfitting. | [link](notes/overfitting-underfitting.md#intuition) |
| **VIF** | Variance inflation factor $1/(1-R_j^2)$ measuring how much a coefficient's variance grows due to collinearity. | [link](notes/14-regression-inference-and-diagnostics.md#diagnostics) |
| **XGBoost** | Regularised gradient boosting using second-order loss approximations. | [link](notes/09-ensembles.md#xgboost--lightgbm--catboost) |

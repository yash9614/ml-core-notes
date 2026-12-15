# ML glossary (terms from the book)

Short definitions of the terms in the key-terms boxes of *Practical Statistics for Data Scientists* that matter for machine learning, written in my own words, plus the model terms the repo uses. 144 terms. Jump: [A](#a) [B](#b) [C](#c) [D](#d) [E](#e) [F](#f) [G](#g) [H](#h) [I](#i) [K](#k) [L](#l) [M](#m) [N](#n) [O](#o) [P](#p) [Q](#q) [R](#r) [S](#s) [T](#t) [U](#u) [V](#v) [W](#w) [X](#x) [Z](#z)

See also the [algorithm comparison](ML_ALGORITHM_COMPARISON.md) and [must-know concepts](MUST_KNOW_CONCEPTS.md).

## A

| Term | Meaning |
|---|---|
| **Accuracy** | Share of predictions that are correct; misleading on rare classes. |
| **Adaboost** | Boosting that reweights misclassified rows and weights each learner by its accuracy. |
| **Adjusted R²** | $R^2$ penalised for the number of predictors; rises only if a new variable helps more than chance. |
| **AIC / BIC** | Information criteria that trade fit against the number of parameters; lower is better, BIC penalises more as $n$ grows. |
| **Alpha ($\alpha$)** | Significance level (type 1 error rate) in testing; also the L1 weight in XGBoost and the cost-complexity parameter in trees. |
| **AUC** | Area under the ROC curve; the probability a random positive scores above a random negative. |

## B

| Term | Meaning |
|---|---|
| **Bagging** | Fit models to bootstrap samples and average or vote. |
| **Bias (model)** | Error from a model too simple to capture the signal. |
| **Bias (sampling)** | Systematic error from how data were collected, not from chance. |
| **Binomial distribution** | Count of successes in a fixed number of independent yes/no trials. |
| **Bonferroni correction** | Use $\alpha/m$ for each of $m$ tests to control the chance of any false positive. |
| **Boosting** | Fit models in sequence, each focused on the errors of the earlier ones. |
| **Bootstrap** | Resample the data with replacement to assess the variability of a statistic. |
| **Boxplot** | Display of median, quartiles and outliers. |

## C

| Term | Meaning |
|---|---|
| **Categorical variable** | Takes a limited set of levels (nominal) or ordered levels (ordinal). |
| **Central limit theorem** | Means of many draws are approximately normal regardless of the data distribution. |
| **Chi-square test** | Compares observed with expected counts in a table. |
| **Classification** | Predicting a categorical outcome. |
| **Cluster** | A group of records that are similar to each other. |
| **Cluster mean (centroid)** | Vector of variable means within a cluster. |
| **Confidence interval** | Range built so that a stated share of repeated samples would cover the true value. |
| **Confounding variable** | Omitted variable related to both predictor and outcome, producing spurious effects. |
| **Confusion matrix** | Table of predicted vs actual classes. |
| **Cook's distance** | Measure of how much a regression changes when one row is removed. |
| **Correlation coefficient** | Standardised linear association between two variables, in $[-1, 1]$. |
| **Correspondence analysis** | PCA-like map of categorical data from a contingency table. |
| **Covariance matrix** | Matrix of pairwise covariances; basis of PCA, LDA and Mahalanobis distance. |
| **Cross-validation** | Rotate which fold is held out to estimate out-of-sample error. |
| **Cutoff (threshold)** | Score above which a record is assigned the positive class. |

## D

| Term | Meaning |
|---|---|
| **Data distribution** | Distribution of individual values, as opposed to the sampling distribution of a statistic. |
| **Data generation** | Creating synthetic rows of a rare class, as in SMOTE. |
| **Data snooping** | Searching so many options that chance findings look real. |
| **Degrees of freedom** | Number of values free to vary after estimating parameters; $n-1$ for a variance, $n-p-1$ for regression residuals. |
| **Dendrogram** | Tree diagram of the merges in hierarchical clustering. |
| **Density plot** | Smoothed histogram. |
| **Deviance** | $-2$ times the log-likelihood; the GLM analogue of the residual sum of squares. |
| **Deviation coding** | Dummy coding that compares each level with the overall mean. |
| **Discriminant function** | Linear combination of predictors that separates classes. |
| **Dissimilarity** | Measure of how different two records or clusters are. |
| **Dummy variable** | 0/1 indicator of one level of a factor. |

## E

| Term | Meaning |
|---|---|
| **Effect size** | Magnitude of the difference you want to detect. |
| **Ensemble** | Combination of many models' predictions. |
| **Entropy** | Impurity measure $-\sum p\log_2 p$; 0 for a pure node. |
| **Expected value** | Probability-weighted average of outcomes. |
| **Exponential distribution** | Time between events in a Poisson process. |
| **Extrapolation** | Predicting outside the range of the training data; unreliable. |

## F

| Term | Meaning |
|---|---|
| **F-statistic** | Ratio of between-group to within-group variability (ANOVA) or explained to unexplained variance (regression). |
| **False discovery rate** | Expected share of rejected hypotheses that are false. |
| **Feature** | A predictor column. |
| **Fitted values** | Predictions for the training rows. |

## G

| Term | Meaning |
|---|---|
| **Gain (XGBoost)** | Improvement in the regularised objective from a split. |
| **Generalized additive model (GAM)** | Regression with a smooth function per predictor. |
| **Generalized linear model (GLM)** | Linear predictor plus a link function and a probability family. |
| **Gini impurity** | $1-\sum p_k^2$; impurity measure for classification trees. |
| **Gower's distance** | Mixed-type distance averaging range-scaled numeric differences and categorical mismatches. |
| **Gradient boosting** | Boosting where each model fits the negative gradient of the loss. |

## H

| Term | Meaning |
|---|---|
| **Heteroskedasticity** | Residual variance that changes with the fitted value. |
| **Hierarchical clustering** | Builds nested clusters by repeatedly merging (or splitting). |
| **Histogram** | Counts of values in bins. |
| **Holdout set** | Data kept aside from training and tuning to assess final performance. |
| **Hyperparameter** | Setting chosen before training (K, depth, learning rate). |
| **Hypothesis test** | Procedure to judge whether an effect could be chance. |

## I

| Term | Meaning |
|---|---|
| **Imbalanced data** | Classes with very unequal frequency. |
| **Influential value** | Record whose removal changes the fit materially. |
| **Interaction** | Effect of one variable that depends on another. |
| **Intercept** | Predicted outcome when all predictors are zero. |
| **Interquartile range (IQR)** | 75th minus 25th percentile. |

## K

| Term | Meaning |
|---|---|
| **K-means** | Clustering that minimises within-cluster sums of squares for a chosen $K$. |
| **K-nearest neighbors (KNN)** | Classify or predict by the $K$ most similar training records. |
| **Knots** | Points where spline pieces join. |

## L

| Term | Meaning |
|---|---|
| **Lasso (L1)** | Penalty on absolute coefficients; shrinks some to exactly zero. |
| **Leakage** | Use of information at training time that would not exist at prediction time. |
| **Leverage** | How unusual a record's predictor values are (hat value). |
| **Lift** | Response rate in a scored top slice divided by the overall rate. |
| **Linkage** | Rule for the distance between clusters (single, complete, average, Ward). |
| **Loadings** | Weights of the original variables in a principal component. |
| **Logistic regression** | GLM for a binary outcome with a logit link. |
| **Logit / log-odds** | $\ln(p/(1-p))$. |
| **Loss function** | Penalty for a prediction error; the training objective. |

## M

| Term | Meaning |
|---|---|
| **MAD** | Median absolute deviation; robust measure of spread. |
| **Mahalanobis distance** | Distance accounting for variable scale and correlation. |
| **Main effect** | Effect of a predictor alone, not through an interaction. |
| **Mean absolute error (MAE)** | Average absolute prediction error. |
| **Model-based clustering** | Clustering by fitting a mixture of probability distributions. |
| **Multi-arm bandit** | Adaptive experiment that shifts traffic toward the better option. |
| **Multicollinearity** | Predictors that are highly correlated or exact combinations of others. |
| **Multiple testing** | Running many tests, which inflates the chance of false positives. |

## N

| Term | Meaning |
|---|---|
| **Naive Bayes** | Classifier multiplying per-feature conditional probabilities under an independence assumption. |
| **Normalization (standardization)** | Subtract the mean and divide by the standard deviation. |

## O

| Term | Meaning |
|---|---|
| **Odds** | $p/(1-p)$. |
| **One-hot encoding** | One 0/1 column for every level of a factor. |
| **Out-of-bag (OOB)** | Rows left out of a tree's bootstrap sample; used to validate. |
| **Outlier** | Value far from the rest; not necessarily wrong. |
| **Overfitting** | Fitting noise so that training error is much lower than error on new data. |
| **Oversample** | Duplicate or bootstrap rare-class rows. |

## P

| Term | Meaning |
|---|---|
| **p-value** | Probability of a result at least as extreme as observed if the null hypothesis were true. |
| **Partial residual plot** | Plot of one predictor's relationship to the outcome after removing the other predictors' effects. |
| **Percentile** | Value below which a given share of the data lies. |
| **Permutation test** | Test built by shuffling labels to create the null distribution. |
| **Poisson distribution** | Number of events in a fixed interval at a constant rate. |
| **Polynomial regression** | Regression with powers of a predictor as terms. |
| **Power** | Probability of detecting a true effect, $1-\beta$. |
| **Precision** | Share of predicted positives that are actually positive. |
| **Prediction interval** | Range for a single new observation. |
| **Principal component** | Linear combination of variables capturing maximal remaining variance. |
| **Pruning** | Cutting back a tree to reduce overfitting. |

## Q

| Term | Meaning |
|---|---|
| **QQ-plot** | Quantiles of the data against theoretical quantiles. |

## R

| Term | Meaning |
|---|---|
| **R-squared** | Share of outcome variance explained by the model. |
| **Random forest** | Bagged trees with random predictor subsets at each split. |
| **Recall (sensitivity)** | Share of actual positives that are found. |
| **Recursive partitioning** | Repeatedly splitting data into more homogeneous parts. |
| **Reference coding** | Dummy coding that compares each level with a baseline level. |
| **Regression to the mean** | Extreme values tend to be followed by less extreme ones. |
| **Regularization** | Penalty or constraint that limits model complexity. |
| **Residual** | Actual minus fitted value. |
| **Residual standard error (RSE)** | Typical residual size, with degrees-of-freedom adjustment. |
| **Ridge (L2)** | Penalty on squared coefficients. |
| **RMSE** | Root mean squared error. |
| **ROC curve** | Recall against (1 − specificity) across all cutoffs. |

## S

| Term | Meaning |
|---|---|
| **Sample** | Subset drawn from a population. |
| **Sampling distribution** | Distribution of a statistic across repeated samples. |
| **Scree plot** | Variance explained by each principal component. |
| **Selection bias** | Bias from how records were chosen. |
| **SMOTE** | Synthetic minority oversampling by interpolating between neighbouring rare rows. |
| **Spline** | Piecewise polynomial joined smoothly at knots. |
| **Standard error** | Standard deviation of a statistic's sampling distribution. |
| **Standardized residual** | Residual divided by its estimated standard deviation. |
| **Stepwise regression** | Adding or dropping variables to improve a criterion such as AIC. |
| **Stochastic gradient boosting** | Gradient boosting with row (and column) subsampling at each step. |
| **Stratified sampling** | Sampling separately within subgroups. |
| **Student's t-distribution** | Bell-shaped, heavier-tailed distribution used for small samples. |
| **Supervised learning** | Learning from data with known outcomes. |

## T

| Term | Meaning |
|---|---|
| **Test statistic** | Number summarising the data's departure from the null. |
| **Type 1 / type 2 error** | False positive / false negative of a test. |

## U

| Term | Meaning |
|---|---|
| **Undersample** | Use fewer rows of the abundant class. |
| **Unsupervised learning** | Finding structure without an outcome variable. |
| **Up-weight / down-weight** | Give rows more or less influence in training. |

## V

| Term | Meaning |
|---|---|
| **Variable importance** | Ranking of how much each predictor contributes to a model. |
| **Variance (model)** | Sensitivity of a fitted model to the particular training sample. |
| **VIF** | Variance inflation factor $1/(1-R_j^2)$. |

## W

| Term | Meaning |
|---|---|
| **Weibull distribution** | Time to failure when the failure rate changes over time. |
| **Weighted regression** | Least squares with row-specific weights. |

## X

| Term | Meaning |
|---|---|
| **XGBoost** | Fast, regularised implementation of stochastic gradient boosting. |

## Z

| Term | Meaning |
|---|---|
| **z-score** | Value expressed in standard deviations from the mean. |

# Interview questions from the book's ML curriculum

Drawn from *Practical Statistics for Data Scientists*, 2nd ed., chapters 4–7 plus the ML-relevant parts of chapters 1–3. Answers are short on purpose: say them out loud, then check. Questions already answered in [questions.md](questions.md) and [codebasics_questions.md](codebasics_questions.md) are not repeated here.

Study material: [book notes](../docs/book_notes/practical_statistics_for_data_scientists/README.md) · math: [ML_MATH.md](../docs/ML_MATH.md) · runnable checks: [code/](../code/README.md).

## Contents

- [Ch 1 to 3 foundations used in ML](#ch-1-to-3-foundations-used-in-ml) (8)
- [Ch 4 Regression and prediction](#ch-4-regression-and-prediction) (16)
- [Ch 5 Classification](#ch-5-classification) (16)
- [Ch 6 Statistical machine learning](#ch-6-statistical-machine-learning) (16)
- [Ch 7 Unsupervised learning](#ch-7-unsupervised-learning) (12)
- [Math quick-fire](#math-quick-fire) (12)
- [Scenario questions](#scenario-questions) (8)

## Ch 1 to 3 foundations used in ML

1. **What is data snooping, and how do you guard against it?** Searching many models, features or subgroups until something looks significant. The winner's score is inflated by chance. Keep a holdout the search never sees, and correct for the number of things tried.
2. **What is target shuffling?** Rerun the full modelling pipeline on randomly permuted labels many times. The shuffled scores form a null distribution; a real model should clearly beat it.
3. **Why does a model's production performance usually drop a little from its best validation score?** Selection on a noisy score picks a model that was partly lucky (regression to the mean). Nested CV or a final untouched test set gives an honest number.
4. **How do you get a confidence interval for a model's AUC or RMSE?** Bootstrap the test set: resample rows with replacement, recompute the metric many times, and take the 2.5th and 97.5th percentiles.
5. **Why is a bigger sample not always better?** If it is biased (self-selected, survivor-only, a different population), more rows just make you more confident in the wrong answer.
6. **What does the standard error of a mean depend on, and why does it matter for model comparison?** $s/\sqrt{n}$. On a small test set the noise in accuracy can be larger than the difference between two models.
7. **What is the multiple-testing problem in feature screening?** Testing 100 useless features at $\alpha = 0.05$ yields about 5 "significant" ones. Use Bonferroni or FDR control, or validate on new data.
8. **Pearson vs Spearman correlation for feature screening?** Pearson measures linear association and is outlier-sensitive; Spearman uses ranks and catches monotonic nonlinear relationships.

## Ch 4 Regression and prediction

1. **Regression for explanation vs prediction: what changes?** For explanation you care about unbiased coefficients, standard errors and confounders. For prediction you care about holdout error, and correlated or "insignificant" variables are fine if they help.
2. **Residual standard error vs RMSE?** Both measure typical error. RSE divides the residual sum of squares by $n - p - 1$ (degrees of freedom), RMSE by $n$.
3. **Confidence interval vs prediction interval?** A CI covers the mean response (or a coefficient); a PI covers one new observation and adds the residual variance, so it is wider and does not shrink to zero with more data.
4. **How would you get a prediction interval without formulas?** Bootstrap: refit on resampled rows, predict, add a randomly drawn residual, repeat, and take percentiles.
5. **What is the dummy variable trap?** Including all $P$ indicator columns plus an intercept makes $X^\top X$ singular. Use $P - 1$ dummies (reference coding).
6. **How do you handle a factor with thousands of levels (zip code) in regression?** Group levels by domain (region), by frequency, or by an initial model's residuals, then bin. Target encoding with out-of-fold estimates is the ML-world equivalent.
7. **What is a confounding variable?** An omitted predictor related to both a feature and the outcome. Its effect is wrongly credited to the included feature.
8. **When do you add an interaction term?** When one variable's effect depends on another's level, for example square footage being worth more in expensive neighbourhoods.
9. **What do leverage and Cook's distance measure?** Leverage (hat value) measures how unusual a row's predictors are; Cook's distance measures how much all fitted values move when that row is dropped.
10. **Does heteroskedasticity bias OLS coefficients?** No. Coefficients stay unbiased; standard errors, p-values and intervals become unreliable. Use robust SEs, a transform or weighted least squares.
11. **Does non-normality of residuals matter?** For formal inference on small data, yes. For prediction, hardly.
12. **What is a partial residual plot for?** Seeing the relationship between one predictor and the outcome after removing the other predictors' effects; curvature means you need a nonlinear term.
13. **Why prefer splines to high-degree polynomials?** Splines bend locally between knots and stay stable at the edges; high-degree polynomials oscillate and explode outside the data.
14. **What is a GAM?** A generalized additive model: the outcome is a sum of smooth functions of each predictor, with smoothness chosen automatically. It is useful for discovering the shape of a relationship.
15. **Stepwise regression: pros and cons?** Quick, automatic subset selection by AIC. But it is greedy, unstable, and its final p-values are over-optimistic; penalized regression or CV usually does better.
16. **When would you use weighted regression?** When rows deserve different influence: aggregated rows with different counts, measurements with known different precision, or down-weighting old data.

## Ch 5 Classification

1. **Why can't you use exact Bayes classification on real data?** It needs training rows that match the new record on every predictor; with several predictors there are none.
2. **Naive Bayes probabilities vs rankings?** The independence assumption biases the probabilities, but the ranking of records is often good, so it is used for ranking.
3. **How does naive Bayes handle a numeric predictor?** Bin it into categories, or model it with a per-class normal density (Gaussian NB).
4. **What does LDA maximize?** The ratio of between-class to within-class variance of the projected data. The solution is $w \propto S_W^{-1}(\mu_1 - \mu_0)$.
5. **LDA vs QDA?** Shared covariance gives linear boundaries; class-specific covariances give quadratic boundaries with more parameters and more variance.
6. **Generative vs discriminative classifier, with examples?** Generative models $P(X \mid y)$ and $P(y)$ (naive Bayes, LDA); discriminative models $P(y \mid X)$ directly (logistic regression).
7. **Why is logistic regression called a GLM?** It combines a probability family (binomial) with a link function (logit) mapping the mean to a linear predictor.
8. **How is logistic regression fitted?** Maximum likelihood via iterative methods (Newton / IRLS or gradient descent), not least squares.
9. **What is deviance?** $-2$ times the log-likelihood; it plays the role of RSS for GLMs and enters AIC.
10. **Interpret a logistic coefficient of 0.7.** A one-unit increase multiplies the odds by $e^{0.7} \approx 2.0$, holding the other variables fixed.
11. **Define specificity and give a case where it matters most.** $TN/(TN + FP)$, the share of true negatives correctly cleared. It matters when false alarms are costly, such as flagging healthy patients for invasive tests.
12. **What does AUC mean in plain words?** The probability that a randomly chosen positive gets a higher score than a randomly chosen negative.
13. **What is lift, and why do marketers like it?** Response rate in the top-scored group divided by the overall rate. It tells them how much better targeting the top decile is than random contact.
14. **Lift vs uplift?** Lift evaluates a model's ranking. Uplift models the incremental effect of a treatment for each individual (who responds *because* of the offer).
15. **After undersampling to 50/50, what happens to predicted probabilities, and how do you fix it?** They are inflated toward the rare class. Recalibrate on the original distribution (or adjust by the sampling ratio) before using them as probabilities.
16. **How do you choose a classification cutoff?** From expected cost or profit: weigh the cost of false positives against false negatives, and pick the threshold that optimizes it on validation data.

## Ch 6 Statistical machine learning

1. **Why is standardization essential for KNN but not for trees?** KNN uses distances, which are dominated by large-unit variables. Trees split one variable at a time, so scale does not matter.
2. **When would you use Mahalanobis distance?** When predictors are correlated and on different scales; it uses the covariance matrix to measure distance in "standard deviation" units.
3. **Why can KNN use all $P$ one-hot columns while regression needs $P-1$?** KNN has no intercept and no matrix inversion, so collinear indicators cause no problem.
4. **What is "KNN as a feature engine"?** Use out-of-fold KNN predictions as an extra feature in another model, adding local neighbour information to a global model.
5. **Why is classification accuracy a poor impurity measure for growing trees?** It changes too little between candidate splits; Gini and entropy are more sensitive to improvements in purity.
6. **What is the complexity parameter in tree pruning?** A penalty per extra split (cost-complexity $\alpha$). Larger values give smaller trees; tune it by cross-validation.
7. **How does a random forest differ from plain bagging?** It also samples a random subset of predictors at each split, which decorrelates the trees and lowers the variance of their average.
8. **What is out-of-bag error, and why is it nearly free?** Each tree skips about 37% of rows; predicting those rows with the trees that did not see them gives a validation estimate without a separate split.
9. **Permutation importance vs impurity importance?** Permutation importance measures the accuracy drop when a variable is shuffled; impurity importance sums Gini decreases. Impurity importance favours continuous and high-cardinality variables.
10. **Does adding more trees to a random forest cause overfitting?** No, more trees only stabilise the average. Overfitting is controlled by tree depth, leaf size and features per split.
11. **AdaBoost vs gradient boosting?** AdaBoost reweights misclassified rows and weights each learner by its accuracy; gradient boosting fits each new tree to the negative gradient (residuals) of a chosen loss.
12. **What is stochastic gradient boosting?** Gradient boosting that fits each tree on a random subsample of rows (and often columns), which adds regularization and speed.
13. **Name the main XGBoost hyperparameters and what each controls.** `eta` (step size), `nrounds` (number of trees), `max_depth` (tree complexity), `subsample` / `colsample_bytree` (randomness), `lambda` / `alpha` (L2 / L1 penalties on leaf weights), `min_child_weight` / `gamma` (minimum gain to split).
14. **Why does a smaller learning rate usually generalize better in boosting?** Each tree makes a small correction, so the ensemble averages many weak steps and overfits more slowly; it needs more rounds (pick them with early stopping).
15. **Why can a heavily regularized boosted model have worse training error but better test error?** Regularization trades a little bias for a large cut in variance; the default model is fitting noise.
16. **How do you tune these models without leaking?** Cross-validation (or a validation set with early stopping) inside the training data, then a single evaluation on the untouched test set.

## Ch 7 Unsupervised learning

1. **What are PCA loadings and scores?** Loadings are the weights defining each component (eigenvectors of the covariance matrix); scores are the data projected onto them.
2. **How many principal components do you keep?** Look for the elbow in the scree plot, or keep enough for a target share of variance (say 80–90%), or choose by downstream CV performance.
3. **Why might PCA's first component be useless if you forget to scale?** It just points along the variable with the largest variance (largest units).
4. **What is correspondence analysis?** A PCA-like method for categorical data that maps the levels of two categorical variables from their contingency table.
5. **Why does K-means need several random starts?** It converges to a local minimum of within-cluster SS that depends on the initial centroids.
6. **How does the book suggest choosing $K$ in K-means?** The elbow helps, but practical considerations (actionable number of segments, stable clusters) usually decide; there is no statistically optimal $K$.
7. **How do you interpret K-means clusters?** By the cluster means (centroids) on each variable, profiling each cluster as a segment.
8. **What linkage options exist in hierarchical clustering, and how do they behave?** Single (min distance, chains), complete (max distance, compact), average, and Ward (minimum increase in within-cluster SS, compact and similar-sized).
9. **Why doesn't hierarchical clustering scale to millions of rows?** It needs the full $n \times n$ distance matrix and repeated merges.
10. **What is model-based clustering?** Fitting a mixture of (usually normal) distributions with EM and choosing the number of components and covariance shape by BIC.
11. **What is Gower's distance?** For mixed data: range-scaled absolute difference for numeric variables, 0/1 mismatch for categorical ones, averaged over variables.
12. **Why are binary (one-hot) variables problematic for K-means and PCA?** They take only two values, so they can dominate distances and variance, and the mean of a binary column is not a category.

## Math quick-fire

1. **Derive the normal equation.** Minimise $\lVert y - X\beta\rVert^2$; the gradient $-2X^\top(y - X\beta) = 0$ gives $\hat{\beta} = (X^\top X)^{-1}X^\top y$.
2. **What is the hat matrix, and what are its diagonal entries?** $H = X(X^\top X)^{-1}X^\top$ maps $y$ to $\hat{y}$; its diagonal entries are the leverages.
3. **Write VIF.** $1/(1 - R_j^2)$, where $R_j^2$ comes from regressing feature $j$ on the others.
4. **Write AIC and BIC.** $2k - 2\ln\hat{L}$ and $k\ln n - 2\ln\hat{L}$.
5. **Gradient of log loss for logistic regression?** $\frac{1}{n}X^\top(\hat{p} - y)$.
6. **Ridge closed form?** $(X^\top X + \lambda I)^{-1}X^\top y$.
7. **Why does lasso produce exact zeros?** The L1 penalty's corners on the axes; with orthonormal features the solution is soft-thresholding.
8. **Gini of a node with proportions 0.8 / 0.2?** $1 - (0.64 + 0.04) = 0.32$.
9. **Variance of an average of $B$ correlated trees?** $\rho\sigma^2 + (1 - \rho)\sigma^2/B$.
10. **Optimal XGBoost leaf weight?** $-G/(H + \lambda)$ with $G$, $H$ the sums of gradients and Hessians in the leaf.
11. **How are PCA's eigenvalues related to the SVD of centred data?** $\lambda_k = \sigma_k^2/(n - 1)$.
12. **Bias–variance decomposition of expected squared error?** $\text{bias}^2 + \text{variance} + \sigma^2$ (irreducible noise).

## Scenario questions

1. **A coefficient you expected to be positive comes out negative. What do you check?** Correlation with other predictors (VIF), confounders, interactions, data errors and influential points; refit with and without suspect variables.
2. **Your loan-default model has AUC 0.80 but the business says it "doesn't work". What do you look at?** The cutoff and costs, lift in the top deciles where action happens, calibration of the probabilities, and whether the training sample matches today's applicants.
3. **You undersampled to train a fraud model; the risk team wants probabilities for pricing. What do you do?** Recalibrate on a sample with the true fraud rate (Platt or isotonic), or correct by the sampling ratio, and verify with a calibration plot.
4. **You have 50 numeric predictors that are highly correlated, and a linear model is unstable. Options?** Ridge or elastic net, PCA then regression, dropping or combining variables by VIF, or a tree ensemble if interpretability is less important.
5. **Customer data has income, age, region and plan type. How do you cluster it?** Gower distance with hierarchical clustering (or k-prototypes), profile clusters on the original variables, and check stability across samples.
6. **A random forest scores 100% on training data. Is that a problem?** Not by itself: fully grown trees memorise training rows. Judge by OOB or CV error.
7. **Boosting validation error starts rising after 300 trees. What do you change?** Use early stopping at the minimum, lower the learning rate (with more rounds), add subsampling, limit depth, or raise `lambda` / `gamma`.
8. **Your stepwise-selected model shows five predictors with p < 0.01. Can you trust those p-values?** No; the selection used the same data. Validate on new data or use cross-validation to judge the model.

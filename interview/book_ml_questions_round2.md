# Interview questions from the book, round 2

More questions drawn from *Practical Statistics for Data Scientists*, 2nd ed., covering what [round 1](book_ml_questions.md) left out: EDA and distributions, sampling, leakage and experiments, deeper regression, classification and imbalance details, tree and boosting specifics, unsupervised details, applied scenarios, short coding questions, and a flashcard list. Nothing here repeats a question from [round 1](book_ml_questions.md), [questions.md](questions.md) or [codebasics_questions.md](codebasics_questions.md).

Study material: [EDA note](../docs/book_notes/practical_statistics_for_data_scientists/01-eda-for-features.md) · [sampling note](../docs/book_notes/practical_statistics_for_data_scientists/02-sampling-leakage-and-experiments.md) · [worked examples](../docs/WORKED_EXAMPLES.md) · [pitfalls](../docs/COMMON_PITFALLS.md) · [algorithm comparison](../docs/ML_ALGORITHM_COMPARISON.md).

## Contents

- [EDA and distributions](#eda-and-distributions) (14)
- [Sampling, leakage and experiments](#sampling-leakage-and-experiments) (18)
- [Regression details](#regression-details) (16)
- [Classification, metrics and imbalance](#classification-metrics-and-imbalance) (16)
- [KNN, trees and ensembles](#knn-trees-and-ensembles) (18)
- [Unsupervised details](#unsupervised-details) (10)
- [Applied scenarios](#applied-scenarios) (14)
- [Short coding questions](#short-coding-questions) (10)
- [Flashcards](#flashcards) (100)

## EDA and distributions

1. **Why does the sample variance divide by $n-1$?** Deviations are measured from the sample mean, which was estimated from the same data, so only $n-1$ deviations are free. Dividing by $n$ would underestimate the population variance.
2. **What is a trimmed mean and when do you use it?** The mean after dropping a fixed share (say 10%) from each tail. It is a compromise between the mean and the median, used when a few extreme values should not dominate but you still want to use most of the data.
3. **Mean is 78k, median is 35k. What does that tell you and what do you do for a linear model?** Strong right skew or a few extreme values. Check the distribution, consider a log transform or a robust loss, and decide whether the extremes are errors.
4. **What does the 1.5 × IQR rule do, and why can it flag many rows on skewed data?** It flags points beyond 1.5 IQR from the quartiles. On a right-skewed variable, the long upper tail is routine, so many legitimate rows fall outside; apply it after a log transform or use a robust-$z$ rule.
5. **How do you read a QQ-plot?** Plot sorted data against theoretical normal quantiles. Points on the line mean normal; an S-shape means heavy tails; a curve that bends away on one side means skew.
6. **Why do heavy tails matter for modelling?** Extremes are more frequent than a normal model expects, so intervals and outlier rules based on normality are too narrow, and squared-error fits get pulled by the tails. Robust losses, transforms or tree models help.
7. **Pearson says 0.02 between $x$ and $y$. Are they unrelated?** Not necessarily: a U-shaped or other nonmonotone relation can give near-zero Pearson. Plot it, and use a nonlinear measure or a model.
8. **One outlier moved a correlation from 0.89 to 0.14. What is a more robust option?** Spearman or Kendall rank correlation, or a robust regression fit; and always inspect the point.
9. **When do you use hexagonal binning instead of a scatterplot?** With tens of thousands of points or more, where plain scatter overplots into a blob. Colour shows density per cell.
10. **How do you explore the relationship between a categorical and a numeric variable?** Boxplots or violin plots by level; look for different medians and spreads. For two categoricals use a contingency table and compare observed to expected counts.
11. **Which probability distribution fits a count of events per hour, and which the time between events?** Poisson for counts at a constant rate, exponential for the gaps between events. Weibull generalises the exponential when the failure rate changes over time.
12. **What is the difference between the data distribution and the sampling distribution?** The data distribution describes individual values (may be skewed). The sampling distribution describes a statistic (such as a mean) across repeated samples; it narrows with $n$ and becomes near-normal by the central limit theorem.
13. **Why is the $t$ distribution used for small samples?** Estimating the standard deviation adds uncertainty; the $t$ distribution has heavier tails to account for it, converging to the normal as degrees of freedom grow.
14. **Should you always standardize a variable before modelling?** No. Needed for distance-based and penalised methods (KNN, K-means, PCA, SVM, ridge/lasso, gradient descent); unnecessary for trees and for plain OLS inference.

## Sampling, leakage and experiments

1. **A bigger sample always reduces error. True?** Only random error. Bias from how rows were selected does not shrink with $n$; a large biased sample can be confidently wrong.
2. **What is stratified sampling and where does it show up in ML?** Sampling separately inside subgroups to guarantee representation. In ML: stratified train/test splits and stratified K-fold, especially for rare classes.
3. **Define data leakage and give three examples.** Information available at training that will not be available when predicting: preprocessing fit on all rows, a feature recorded after the outcome, the same entity in both training and validation, future data in a time-series training set.
4. **Why does selecting features before cross-validation give inflated scores?** The selection already looked at the labels of the validation rows, so every fold is optimistic. On pure noise it can produce 0.78 accuracy when the truth is 0.50. Put selection inside a Pipeline.
5. **A customer appears 10 times in the data. How do you split?** By customer (GroupKFold or a grouped train/test split). A random row split lets the model recognise customers rather than learn the pattern.
6. **Why not use random K-fold for a forecasting model?** It trains on the future to predict the past. Use rolling or expanding-window validation in time order.
7. **What is regression to the mean in model selection?** The best-looking model on a validation set was partly lucky; on new data its score drifts toward the average. Evaluate the finalist on untouched data.
8. **What is the standard error of the mean and what does it imply for test-set size?** $s/\sqrt{n}$. To halve the error in an estimated accuracy you need about four times as many test rows.
9. **Explain the bootstrap in three steps.** Draw $n$ rows with replacement; recompute the statistic; repeat thousands of times and read the spread (standard error, percentile interval).
10. **Why can you bootstrap a median or AUC but not use a simple formula?** There is no convenient closed-form sampling distribution; resampling approximates it directly.
11. **Interpret a 95% confidence interval correctly.** If you repeated the whole procedure many times, about 95% of such intervals would contain the true value. It is not "a 95% chance the true value is in this interval".
12. **What is a p-value, and what is it not?** The probability of seeing a result at least this extreme if the null hypothesis were true. It is not the probability the null is true and says nothing about effect size or importance.
13. **How does a permutation test work?** Combine groups, shuffle labels many times, compute the statistic each time to build the null distribution, and see where the observed value falls.
14. **You test 100 candidate features at $\alpha = 0.05$. What happens and what do you do?** You expect about 5 false positives. Control with Bonferroni (strict) or Benjamini–Hochberg (false discovery rate), or confirm on held-out data.
15. **What are type 1 and type 2 errors, and what is power?** Type 1: false positive (rate $\alpha$). Type 2: false negative (rate $\beta$). Power $= 1-\beta$, the chance of detecting a true effect.
16. **What determines the sample size needed for an A/B test?** Baseline rate, the smallest effect you care about, $\alpha$ and desired power. Halving the detectable effect needs about four times the data.
17. **Why is peeking at an A/B test until it is significant a problem?** Each look is another chance for a false positive, inflating the type 1 error far above $\alpha$. Fix the sample size in advance or use a sequential design.
18. **When would you use a multi-armed bandit instead of an A/B test?** When the cost of showing the worse option matters and you want to shift traffic to the winner during the test; the price is a less clean estimate of the difference.

## Regression details

1. **What does "held fixed" mean in a coefficient interpretation, and why does it matter?** The coefficient is the effect of that variable when the others are unchanged. Adding or removing correlated predictors changes it, so it is not a property of the variable alone.
2. **Why can RMSE and $R^2$ both look good while the model is wrong?** They summarise fit, not validity. Patterned residuals, influential points, extrapolation or leakage can all coexist with a good number.
3. **Why does $R^2$ never decrease when you add a predictor, and what replaces it?** Least squares can always use the extra column at least as well as ignoring it. Use adjusted $R^2$, AIC/BIC or cross-validated error.
4. **What is the difference between a main effect and an interaction?** A main effect is a predictor's own contribution; an interaction means its effect depends on another variable's level. With an interaction the main-effect coefficient is the slope when the other variable is zero (or at its reference level).
5. **How do reference coding and deviation coding differ?** Reference coding compares each level with a baseline (intercept = baseline mean). Deviation coding compares each level with the grand mean (intercept = mean of group means).
6. **Why is the bootstrap useful for a regression prediction interval?** It builds the interval from resampled data and resampled residuals, with no normality assumption.
7. **What is a partial residual plot and what do you do with a curve in it?** It plots the part of the outcome attributable to one predictor after removing the others. A curve means a linear term is inadequate; add a polynomial, spline or GAM term.
8. **Heteroskedasticity is present. Which results are wrong?** Standard errors, t-tests and intervals. Coefficient estimates remain unbiased. Fix with robust (HC) standard errors, a variance-stabilising transform, or weighted least squares.
9. **When are non-normal residuals a problem?** For small-sample inference (p-values, intervals). For prediction and for large $n$ they matter little.
10. **A single point flips the slope. How do you decide what to do?** Check it for data error; compute leverage and Cook's distance; refit with and without it and report both. Remove it only with a justification, never just because it hurts the fit.
11. **How would you handle a zip-code feature with 2,000 levels in regression?** Group sparse levels, aggregate by geography, or replace the factor with a summary such as the median residual of an initial model and then bin, and verify out of fold. Using 1,999 dummies invites overfitting.
12. **What is a GAM and when is it better than a polynomial?** A sum of smooth per-variable functions with the smoothness learned. Better when the shape is unknown and when high-degree polynomials oscillate at the edges.
13. **Why can stepwise regression mislead?** It searches a huge space of subsets using the same data, so the selected model's p-values and $R^2$ are optimistic, and the choice is unstable. Use cross-validation or penalised regression.
14. **What is weighted regression for, with an example?** Giving rows different influence: rows that are averages of $m$ records (weight $m$), recent data (higher weight), or measurements with known unequal precision.
15. **Name two reasons a coefficient can have the opposite sign to your intuition.** Correlation with another predictor (multicollinearity) and an omitted confounder; also data errors and influential points.
16. **Why do prediction intervals not shrink to zero as $n$ grows?** They contain the irreducible noise of a single new observation, $\sigma^2$, in addition to the estimation uncertainty that shrinks.

## Classification, metrics and imbalance

1. **Why are naive Bayes probabilities poorly calibrated?** The independence assumption double-counts correlated evidence, pushing probabilities toward 0 and 1. Ranking can still be good; calibrate if you need probabilities.
2. **What happens to naive Bayes if a category never appears with a class in training?** The product becomes zero. Laplace smoothing adds a small count to every level to avoid that.
3. **When would you pick LDA over logistic regression?** Small samples with roughly normal predictors and similar class covariances, or when you want a supervised low-dimensional projection. Logistic is safer when predictors are non-normal or categorical.
4. **What is the maximum number of LDA discriminant axes?** $\min(K-1, p)$ for $K$ classes and $p$ predictors.
5. **Logistic regression coefficients are 2.0 and −1.0 for $x_1$ and $x_2$. Interpret them.** Each unit of $x_1$ multiplies the odds by $e^{2.0} \approx 7.4$; each unit of $x_2$ multiplies them by $e^{-1.0} \approx 0.37$, holding the other fixed.
6. **Why is deviance used in GLMs?** It generalises the residual sum of squares: $-2\ln$ likelihood relative to a saturated model, used for comparing nested models and in AIC.
7. **Accuracy is 99% on 1%-positive data. What do you report instead?** Recall, precision, PR-AUC, lift in the top slice, and expected cost at a chosen cutoff, with a baseline for comparison.
8. **ROC-AUC is 0.91 but the product team is unhappy. Why?** With rare positives a small false-positive rate still means many false alarms per true hit; precision can be low. Look at the PR curve and the metric at the operating cutoff.
9. **Why plot lift by decile?** It shows how concentrated the positives are in the top-scored groups, directly answering how much better than random a campaign is when you can only contact a fraction.
10. **Distinguish lift from uplift.** Lift measures model ranking against the base rate. Uplift measures the incremental effect of an action per person (treated minus untreated outcome), which needs randomized treatment data.
11. **You undersampled the majority to balance training. What must you fix afterwards?** Predicted probabilities are inflated; correct them by the prior ratio (odds scale) or calibrate on unmodified validation data. Ranking metrics are unaffected.
12. **Where in the pipeline must resampling (SMOTE, over/undersampling) happen?** Inside the training folds only; resampling before splitting puts copies or neighbours of validation rows in training.
13. **How does SMOTE create a new row?** Pick a rare-class row and one of its $k$ nearest rare neighbours, then place a point at a random position on the line segment between them.
14. **Name four ways to deal with imbalance without resampling.** Class weights, a lower cutoff, cost-sensitive loss, and algorithms/metrics suited to rare events (PR-AUC, anomaly detection).
15. **Cost of a miss is 50, a false alarm is 1. Where do you set the cutoff for calibrated probabilities?** At $1/51 \approx 0.02$: flag when $p\,c_{FN} > (1-p)\,c_{FP}$.
16. **What is the difference between sensitivity and precision?** Sensitivity (recall) asks "of the real positives, how many did we catch?" Precision asks "of the ones we flagged, how many were real?" Different denominators, different trade-offs.

## KNN, trees and ensembles

1. **Why is KNN called a lazy learner?** It does no fitting; all the work happens at prediction time by searching the stored data.
2. **What goes wrong with KNN as the number of features grows?** Distances concentrate (everything is "far"), irrelevant features add noise, and scoring cost rises. Select features or reduce dimension first.
3. **How would you use KNN to improve a gradient-boosting model?** Compute out-of-fold KNN class probabilities and add them as a feature: it injects local neighbourhood information.
4. **Why is accuracy not used as the split criterion in trees?** It is insensitive: many splits give the same accuracy even though one leaves purer nodes. Gini and entropy reward purity improvements.
5. **What does cost-complexity pruning minimise?** Training loss plus $\alpha$ times the number of leaves. $\alpha$ is chosen by cross-validation along the pruning path.
6. **A tree predicts the same value beyond the largest training $x$. Why?** Each leaf predicts a constant (the mean of its rows); it cannot continue a trend.
7. **How can trees handle missing values or categorical variables?** Implementations differ: surrogate splits, a separate branch for missing, native categorical splits, or encoding beforehand. Check your library.
8. **Why does bagging help trees but not a linear regression much?** Deep trees are low-bias, high-variance, so averaging cuts variance. Linear regression is stable (low variance) and bootstrap averages are nearly the same fit.
9. **Why does a random forest sample features at each split?** To decorrelate trees. Without it, the strongest predictor dominates every tree, so trees stay correlated and averaging helps less.
10. **What is the variance of the average of $B$ trees with correlation $\rho$?** $\rho\sigma^2 + (1-\rho)\sigma^2/B$. More trees shrink the second term only.
11. **How can you get a random forest's validation error without a validation set?** Out-of-bag error: predict each row with the trees that did not see it.
12. **Why is impurity-based importance biased?** It favours continuous and high-cardinality features, which offer more candidate split points. Permutation importance on held-out data is more trustworthy (but still affected by correlated features).
13. **Describe the gradient boosting loop.** Start from a constant; compute the negative gradient (residuals for squared loss); fit a small tree to it; add it scaled by the learning rate; repeat.
14. **What does each XGBoost hyperparameter do:** `eta`, `max_depth`, `subsample`, `colsample_bytree`, `lambda`, `alpha`, `gamma`? Step size; tree complexity; row sampling; column sampling; L2 and L1 on leaf weights; minimum loss reduction to make a split.
15. **How do you choose the number of boosting rounds?** Early stopping on a validation set (or cross-validation), with a small learning rate; report the round count where validation loss bottoms out.
16. **Why can a boosted model with worse training error beat the default on test data?** Strong regularization trades bias for lower variance, which matters when the default overfits.
17. **When would you prefer a random forest to boosting?** When you need robustness with little tuning, noisy labels, parallel training, or free OOB validation; boosting usually wins with careful tuning.
18. **Why do tree ensembles not need feature scaling?** Splits depend on the order of values within a single feature, not on distances or magnitudes.

## Unsupervised details

1. **Why can PCA components change sign between runs?** An eigenvector is defined up to a sign; the direction is the same. Interpret magnitudes and relative signs.
2. **What does it mean if PC1 loadings all have the same sign?** A common factor: all variables move together (the book's stock example is a market-wide factor).
3. **How do you decide how many components to keep?** Scree elbow, a cumulative-variance target (80–90%), or the number that maximises downstream cross-validated performance.
4. **What is the difference between PCA and correspondence analysis?** PCA works on numeric data and covariance; correspondence analysis works on a categorical contingency table and maps category levels.
5. **Why does K-means prefer similarly sized, round clusters?** It minimises squared distance to a centroid, so a cluster is the Voronoi region of its mean.
6. **What are the pros and cons of the elbow method?** Simple and visual; but the elbow is often unclear, and the book argues the business use should decide $K$.
7. **Which linkage would you try first and why?** Ward or average/complete for compact clusters; single linkage only when you expect chains. Compare dendrograms and stability.
8. **Why is hierarchical clustering hard on millions of rows?** It needs all pairwise distances ($O(n^2)$ memory) and repeated merges.
9. **How does model-based clustering decide the number of clusters?** Fit mixtures with different $K$ and covariance structures, then choose the lowest BIC.
10. **How do you cluster rows with both numeric and categorical columns?** Compute Gower distance and run hierarchical clustering (or k-medoids); profile the clusters on original variables.

## Applied scenarios

1. **Your model's CV score is 0.95 but production is 0.70. List five suspects.** Leakage in preprocessing; the same entity on both sides of the split; features unavailable at prediction time; time-based drift (random split on temporal data); train and production populations differ (selection bias).
2. **A stakeholder asks "is price drop X causing sales growth?" using a regression on observational data.** A coefficient alone is not causal. Check confounders (season, promotion), interactions, and ideally run a randomized test.
3. **A regression on house prices has a huge VIF for bedrooms and square footage. Do you drop one?** Not automatically. If you need prediction, keep both (maybe with ridge). If you need clean interpretation, drop or combine them (for example square feet per bedroom).
4. **Your classifier flags 5% of customers as churners; only 1% actually churn.** The model is over-flagging: raise the cutoff using costs, check calibration (especially if you rebalanced), and use precision at the top-$k$ the retention team can act on.
5. **A Kaggle-style model ranks first on validation but poorly on the hidden test set.** Likely over-tuning on the validation set (data snooping). Use nested or repeated CV, simpler models, and stop searching once differences are inside noise.
6. **You have 12,000 rows, 800 columns and few strong signals.** Regularized models (lasso, elastic net) or boosted trees with early stopping; apply selection inside CV; report with bootstrap intervals.
7. **How do you decide between a logistic regression and a gradient-boosted model?** Compare on identical folds with the business metric. If boosting is not clearly better (within noise), take logistic for interpretability and cheaper scoring.
8. **Two nearly identical campaign offers are being A/B tested and the difference is small.** Compute the sample size for the effect you care about; if unreachable, accept the effect cannot be detected, or test a bolder change.
9. **A feature is missing for 40% of rows.** Check why (missing at random or not); impute inside the pipeline; add a missing-indicator; consider tree models that handle missingness natively.
10. **A clustering produces 6 segments that nobody can act on.** Revisit $K$ with the business, check stability across resamples, profile on actionable variables, and consider fewer, more distinct segments.
11. **How would you explain a random forest's prediction to a regulator?** Provide permutation importance, partial-dependence plots and local explanations, or fall back to a more interpretable model (logistic regression or a small tree) if rules are required.
12. **Fraud rate is 0.1%. Outline your modelling plan.** Stratified splits; features and leakage review; PR-AUC and cost-based cutoff; class weights or undersampling inside folds; calibrate; monitor drift and precision at the review capacity.
13. **Your coefficient estimates change a lot between samples but predictions are stable.** Classic multicollinearity: the sum of correlated coefficients is stable, individual ones are not. Use ridge or combine the variables if you need coefficients.
14. **Your boosted model's validation loss starts rising after 300 trees while training loss keeps falling.** Overfitting. Use early stopping at the minimum, reduce the learning rate, add subsampling, shallower trees, or larger $\lambda$/$\gamma$.

## Short coding questions

### C1. Write the normal-equation fit and check it against scikit-learn

```python
import numpy as np
from sklearn.linear_model import LinearRegression

def ols(X, y):
    Xd = np.column_stack([np.ones(len(X)), X])
    return np.linalg.solve(Xd.T @ Xd, Xd.T @ y)       # solve; do not invert

X = np.random.default_rng(0).normal(size=(50, 3)); y = X @ [1, 2, 3] + 4
sk = LinearRegression().fit(X, y)
assert np.allclose(ols(X, y), np.r_[sk.intercept_, sk.coef_])
```

Use `solve` (or QR/SVD) rather than an explicit inverse for stability.

### C2. Leak-free preprocessing in cross-validation

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

pipe = make_pipeline(StandardScaler(), SelectKBest(f_classif, k=20), LogisticRegression(max_iter=1000))
scores = cross_val_score(pipe, X, y, cv=5)
```

Every step is refit on each training fold, so the validation fold never influences scaling or selection.

### C3. Bootstrap a 95% interval for a metric

```python
import numpy as np
from sklearn.metrics import roc_auc_score

def boot_auc(y, p, B=2000, seed=0):
    rng = np.random.default_rng(seed); out = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            out.append(roc_auc_score(y[i], p[i]))
    return np.percentile(out, [2.5, 97.5])
```

Skip resamples with a single class.

### C4. Compute Gini impurity and the best threshold for one feature

```python
import numpy as np

def gini(y): p = np.bincount(y) / len(y); return 1 - (p ** 2).sum()

def best_split(x, y):
    xs = np.sort(np.unique(x)); best = (np.inf, None)
    for t in (xs[:-1] + xs[1:]) / 2:
        L, R = y[x <= t], y[x > t]
        imp = (len(L) * gini(L) + len(R) * gini(R)) / len(y)
        best = min(best, (imp, t))
    return best
```

### C5. AUC without sklearn

```python
def auc(y, s):
    pos, neg = s[y == 1], s[y == 0]
    return ((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean())
```

This is the probability a random positive outranks a random negative, counting ties as half.

### C6. Correct predicted probabilities after undersampling

```python
def prior_correct(q, true_rate, sampled_rate=0.5):
    odds = q / (1 - q) * (true_rate / (1 - true_rate)) / (sampled_rate / (1 - sampled_rate))
    return odds / (1 + odds)
```

Only the probabilities change; ranking metrics do not.

### C7. Weighted least squares by hand

```python
import numpy as np
def wls(X, y, w):
    Xd = np.column_stack([np.ones(len(X)), X]); W = np.diag(w)
    return np.linalg.solve(Xd.T @ W @ Xd, Xd.T @ W @ y)
```

Equivalent to ordinary least squares after scaling each row by $\sqrt{w_i}$.

### C8. PCA with NumPy only

```python
import numpy as np
def pca(X, k):
    Z = (X - X.mean(0)) / X.std(0, ddof=1)
    vals, vecs = np.linalg.eigh(np.cov(Z.T))
    order = np.argsort(vals)[::-1][:k]
    return Z @ vecs[:, order], vals[order] / vals.sum()
```

Returns scores and explained-variance ratios.

### C9. K-means in ten lines

```python
import numpy as np
def kmeans(X, k, iters=100, seed=0):
    rng = np.random.default_rng(seed); C = X[rng.choice(len(X), k, replace=False)]
    for _ in range(iters):
        lab = np.linalg.norm(X[:, None] - C[None], axis=2).argmin(1)
        new = np.array([X[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(k)])
        if np.allclose(new, C): break
        C = new
    return lab, C
```

Guard against empty clusters and run several seeds.

### C10. Choose a probability cutoff by expected cost

```python
import numpy as np
def best_cutoff(y, p, c_fn=50, c_fp=1):
    ts = np.linspace(0.001, 0.999, 500)
    cost = [c_fn * ((p < t) & (y == 1)).sum() + c_fp * ((p >= t) & (y == 0)).sum() for t in ts]
    return ts[int(np.argmin(cost))]
```

## Flashcards

One-line answers for rapid revision. Cover the right side and say it aloud.

**EDA and distributions**

- **Robust spread measures?** → MAD and IQR.
- **Why $n-1$?** → One degree of freedom is used estimating the mean.
- **Mean ≫ median means?** → Right skew or extreme values.
- **Best transform for right-skewed positives?** → Log (or square root).
- **QQ-plot S-shape?** → Heavy tails.
- **Spearman vs Pearson?** → Rank-based, robust and monotone vs linear and outlier-sensitive.
- **Densest scatter fix?** → Hexagonal binning or contours.
- **Counts per interval?** → Poisson.
- **Time between events?** → Exponential.
- **Time to failure with changing hazard?** → Weibull.
- **Fat-tailed small-sample distribution?** → Student's $t$.
- **Outlier rule that ignores skew?** → $\lvert z\rvert > 3$ (misleading on skewed data).
- **Which models need scaling?** → KNN, K-means, PCA, SVM, penalised and gradient-descent models.
- **Which do not?** → Trees and ensembles of trees.

**Sampling, leakage and experiments**

- **Bias shrinks with $n$?** → No.
- **Standard error of a mean?** → $s/\sqrt{n}$.
- **CLT says?** → Means of many draws are near-normal.
- **Bootstrap draws?** → With replacement, same size as the sample.
- **Share of rows left out of a bootstrap sample?** → About 37%.
- **Share included?** → About 63%.
- **Leaky pipeline fix?** → Fit all preprocessing inside the CV folds.
- **Entity repeated across rows?** → GroupKFold.
- **Time-ordered data?** → Split forward in time.
- **p-value in a phrase?** → Chance of data this extreme if the null were true.
- **Permutation test builds?** → The null distribution by shuffling labels.
- **Expected false positives from $m$ tests at $\alpha$?** → $m\alpha$.
- **FDR control method?** → Benjamini–Hochberg.
- **Strictest correction?** → Bonferroni ($\alpha/m$).
- **Power?** → $1-\beta$.
- **Effect half as big needs?** → About four times the sample.
- **Peeking at an A/B test does what?** → Inflates false positives.
- **Bandit versus A/B?** → Adaptive allocation versus fixed split.

**Regression**

- **OLS solution?** → $(X^\top X)^{-1}X^\top y$.
- **Residuals sum to?** → Zero (with an intercept).
- **RSE denominator?** → $n-p-1$.
- **$R^2$ with more variables?** → Never decreases.
- **Dummy count for $P$ levels?** → $P-1$ with an intercept.
- **Prediction interval vs CI?** → PI adds the noise term; wider.
- **Leverage large means?** → Unusual predictor values.
- **Cook's distance combines?** → Leverage and residual size.
- **VIF above about 5–10?** → Problematic collinearity.
- **Heteroskedasticity breaks?** → Standard errors, not coefficients.
- **Interaction term?** → Product of two predictors.
- **Confounder?** → Omitted common cause.
- **Spline vs polynomial?** → Local pieces vs global powers; splines behave at the edges.
- **Ridge shrinks to exactly zero?** → No; lasso does.
- **Stepwise criterion?** → AIC (or BIC).
- **Weighted regression weight for an average of $m$ rows?** → $m$.
- **Cook's distance rule of thumb?** → Flag above about $4/(n-k-1)$ (a prompt to look, not a verdict).

**Classification**

- **Naive Bayes assumption?** → Predictors independent given the class.
- **Laplace smoothing prevents?** → Zero probabilities.
- **LDA assumption?** → Normal classes, shared covariance.
- **QDA difference?** → Class-specific covariance, quadratic boundary.
- **Logit?** → $\ln(p/(1-p))$.
- **Odds ratio?** → $e^{\beta}$.
- **Logistic fitted by?** → Maximum likelihood (iterative).
- **Deviance?** → $-2\ln$ likelihood (relative to saturated).
- **Specificity?** → $TN/(TN+FP)$.
- **Recall?** → $TP/(TP+FN)$.
- **Precision?** → $TP/(TP+FP)$.
- **AUC meaning?** → P(random positive outranks random negative).
- **AUC of a coin flip?** → 0.5.
- **Lift?** → Top-slice response rate over base rate.
- **Uplift?** → Individual treatment effect.
- **Rare-class honest curve?** → Precision–recall.
- **SMOTE?** → Interpolate between a rare row and its rare neighbour.
- **After rebalancing, fix?** → Prior-correct or calibrate probabilities.
- **Cost-optimal cutoff?** → $c_{FP}/(c_{FP}+c_{FN})$ for calibrated $p$.

**KNN, trees, ensembles**

- **KNN trains?** → Nothing; it stores rows.
- **KNN needs?** → Standardized features.
- **Larger $K$ means?** → Smoother, more bias, less variance.
- **Mahalanobis uses?** → The covariance matrix.
- **Gini of 50/50 two classes?** → 0.5.
- **Entropy of 50/50?** → 1 bit.
- **Pruning parameter?** → $\alpha$ (cost-complexity), chosen by CV.
- **Tree extrapolates?** → No.
- **Bagging reduces?** → Variance.
- **Boosting reduces?** → Bias (then variance with shrinkage).
- **Random forest adds to bagging?** → Random feature subsets per split.
- **OOB error?** → Validation from rows not in each tree's sample.
- **Importance more reliable?** → Permutation.
- **More trees in a forest overfit?** → No.
- **Boosting stops by?** → Early stopping on validation loss.
- **XGBoost learning rate name?** → `eta`.
- **XGBoost L2 / L1?** → `lambda` / `alpha`.
- **Min loss reduction to split?** → `gamma`.
- **Pseudo-residual for squared loss?** → $y - F$.
- **AdaBoost weight of a stump?** → $\tfrac12\ln\frac{1-\varepsilon}{\varepsilon}$.

**Unsupervised**

- **PCA directions are?** → Eigenvectors of the covariance matrix.
- **Variance of PC $k$?** → Its eigenvalue.
- **PCA on unscaled data?** → Dominated by the largest-variance variable.
- **Scree plot shows?** → Variance per component.
- **K-means objective?** → Within-cluster sum of squares.
- **K-means converges to?** → A local minimum.
- **Dendrogram cut gives?** → A chosen number of clusters.
- **Single linkage risk?** → Chaining.
- **Model-based clustering selects $K$ by?** → BIC.
- **Gower distance is for?** → Mixed numeric and categorical data.
- **Correspondence analysis is for?** → Categorical contingency tables.
- **Silhouette range?** → $-1$ to $1$.

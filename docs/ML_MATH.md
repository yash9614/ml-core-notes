# Important maths for machine learning

The math behind the curriculum in *Practical Statistics for Data Scientists* (2nd ed., ch. 4–7) and the algorithm notes in this repo. Every section has the formula, what each symbol means, and a one-line intuition. The runnable checks live in [`code/`](../code/README.md).

Notation: $n$ rows, $p$ features, $X \in \mathbb{R}^{n \times p}$ (with a leading column of ones when there is an intercept), target $y \in \mathbb{R}^n$, weights $w$ (also written $\beta$), prediction $\hat{y}$.

## Contents

1. [Linear algebra you actually need](#1-linear-algebra-you-actually-need)
2. [Least squares and the normal equation](#2-least-squares-and-the-normal-equation)
3. [Regression inference: standard errors, intervals, R-squared](#3-regression-inference-standard-errors-intervals-r-squared)
4. [Regression diagnostics: leverage, influence, VIF](#4-regression-diagnostics-leverage-influence-vif)
5. [Model selection: AIC, BIC, cross-validation](#5-model-selection-aic-bic-cross-validation)
6. [Gradient descent](#6-gradient-descent)
7. [Cost functions](#7-cost-functions)
8. [Logistic regression: sigmoid, odds, log loss](#8-logistic-regression-sigmoid-odds-log-loss)
9. [Regularization: L2, L1, elastic net](#9-regularization-l2-l1-elastic-net)
10. [Naive Bayes and discriminant analysis](#10-naive-bayes-and-discriminant-analysis)
11. [Distances and scaling](#11-distances-and-scaling)
12. [Decision trees: entropy, Gini, pruning](#12-decision-trees-entropy-gini-pruning)
13. [Ensembles: bagging, AdaBoost, gradient boosting, XGBoost](#13-ensembles-bagging-adaboost-gradient-boosting-xgboost)
14. [SVM margins and kernels](#14-svm-margins-and-kernels)
15. [PCA: covariance, eigenvectors, SVD](#15-pca-covariance-eigenvectors-svd)
16. [Clustering: K-means, linkage, Gaussian mixtures](#16-clustering-k-means-linkage-gaussian-mixtures)
17. [Evaluation metrics](#17-evaluation-metrics)
18. [Bias–variance decomposition](#18-biasvariance-decomposition)
19. [Resampling: bootstrap and cross-validation](#19-resampling-bootstrap-and-cross-validation)

```mermaid
flowchart LR
    LA[Linear algebra] --> LS[Least squares]
    LA --> PCA[PCA / SVD]
    LS --> INF[Inference & diagnostics]
    LS --> REG[Regularization]
    CAL[Calculus] --> GD[Gradient descent]
    GD --> LOG[Logistic regression]
    GD --> GB[Gradient boosting]
    PROB[Probability] --> NB[Naive Bayes / LDA]
    PROB --> LOG
    PROB --> GMM[Gaussian mixtures]
    INFO[Entropy / impurity] --> TREE[Decision trees]
    TREE --> BAG[Bagging / random forest]
    TREE --> GB
    DIST[Distances] --> KNN[KNN]
    DIST --> KM[K-means / hierarchical]
    LS --> SVM[SVM margins]
    INF --> MET[Metrics & validation]
    LOG --> MET
```

---

## 1. Linear algebra you actually need

- **Dot product:** $a^\top b = \sum_i a_i b_i = \lVert a \rVert \lVert b \rVert \cos\theta$. A linear model's score is a dot product $w^\top x$.
- **Norms:** $\lVert w \rVert_2 = \sqrt{\sum_j w_j^2}$ (ridge), $\lVert w \rVert_1 = \sum_j \lvert w_j \rvert$ (lasso).
- **Matrix–vector product:** $\hat{y} = Xw$ predicts every row at once.
- **Transpose and Gram matrix:** $X^\top X$ is $p \times p$, symmetric, and holds every pairwise feature dot product. Centred and divided by $n-1$ it is the covariance matrix.
- **Inverse and rank:** $X^\top X$ is invertible only when the columns are linearly independent. Perfect multicollinearity (a dummy for every level plus an intercept) makes it singular.
- **Eigen-decomposition:** for symmetric $S$, $S v = \lambda v$, and $S = V \Lambda V^\top$ with orthonormal $V$. This is PCA.
- **SVD:** $X = U \Sigma V^\top$ works for any matrix and is the numerically stable route to least squares and PCA.

## 2. Least squares and the normal equation

Model: $y = X\beta + \varepsilon$. Least squares picks $\beta$ to minimise the residual sum of squares:

$$
\text{RSS}(\beta) = \sum_{i=1}^{n} (y_i - x_i^\top \beta)^2 = (y - X\beta)^\top (y - X\beta)
$$

Set the gradient to zero, $\nabla_\beta \text{RSS} = -2X^\top(y - X\beta) = 0$, to get the **normal equations** and their solution:

$$
X^\top X \hat{\beta} = X^\top y \quad\Longrightarrow\quad \hat{\beta} = (X^\top X)^{-1} X^\top y
$$

- **Simple regression** reduces to $\hat{b}_1 = \dfrac{\sum (x_i - \bar{x})(y_i - \bar{y})}{\sum (x_i - \bar{x})^2} = r \dfrac{s_y}{s_x}$ and $\hat{b}_0 = \bar{y} - \hat{b}_1 \bar{x}$.
- **Geometry:** $\hat{y} = X\hat{\beta} = Hy$ with the **hat matrix** $H = X(X^\top X)^{-1}X^\top$. $\hat{y}$ is the orthogonal projection of $y$ onto the column space of $X$, so residuals are orthogonal to every feature: $X^\top e = 0$.
- **In practice** solve $X^\top X \beta = X^\top y$ with a solver or QR/SVD; never form the inverse. Cost is about $O(np^2 + p^3)$, which is why gradient descent wins when $p$ is huge.
- **Weighted least squares** (book: weighted regression) minimises $\sum_i w_i (y_i - x_i^\top\beta)^2$, giving $\hat{\beta} = (X^\top W X)^{-1} X^\top W y$.

## 3. Regression inference: standard errors, intervals, R-squared

Residual standard error (book: RSE) uses degrees of freedom; RMSE does not:

$$
\text{RMSE} = \sqrt{\frac{1}{n}\sum_i (y_i - \hat{y}_i)^2} \qquad \text{RSE} = \hat{\sigma} = \sqrt{\frac{1}{n-p-1}\sum_i (y_i - \hat{y}_i)^2}
$$

Coefficient covariance and the t-statistic:

$$
\widehat{\text{Var}}(\hat{\beta}) = \hat{\sigma}^2 (X^\top X)^{-1} \qquad t_j = \frac{\hat{\beta}_j}{\text{SE}(\hat{\beta}_j)} \sim t_{n-p-1}
$$

- **Confidence interval for a coefficient:** $\hat{\beta}_j \pm t_{\alpha/2,\,n-p-1}\,\text{SE}(\hat{\beta}_j)$.
- **Confidence interval for the mean response** at $x_0$: $\hat{y}_0 \pm t\,\hat{\sigma}\sqrt{x_0^\top (X^\top X)^{-1} x_0}$.
- **Prediction interval for one new value** adds the irreducible noise: $\hat{y}_0 \pm t\,\hat{\sigma}\sqrt{1 + x_0^\top (X^\top X)^{-1} x_0}$. It is always wider and never shrinks to zero as $n$ grows.

Goodness of fit:

$$
R^2 = 1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2} \qquad R^2_{\text{adj}} = 1 - (1 - R^2)\frac{n-1}{n-p-1}
$$

The F-statistic for "all slopes are zero" is $F = \dfrac{(\text{TSS} - \text{RSS})/p}{\text{RSS}/(n-p-1)}$.

## 4. Regression diagnostics: leverage, influence, VIF

- **Leverage** of row $i$ is the hat-matrix diagonal $h_{ii} = x_i^\top (X^\top X)^{-1} x_i$. It lies in $[1/n, 1]$, averages $(p+1)/n$, and a common flag is $h_{ii} > 2(p+1)/n$.
- **Standardized (studentized) residual:** $r_i = \dfrac{e_i}{\hat{\sigma}\sqrt{1 - h_{ii}}}$. The externally studentized version refits without row $i$. $\lvert r_i \rvert > 2.5$ to $3$ suggests an outlier.
- **Cook's distance** combines both, measuring how far all fitted values move when row $i$ is dropped:

$$
D_i = \frac{r_i^2}{p+1} \cdot \frac{h_{ii}}{1 - h_{ii}}
$$

A common flag is $D_i > 4/(n - p - 1)$.

- **Variance inflation factor:** regress feature $j$ on all other features to get $R_j^2$, then

$$
\text{VIF}_j = \frac{1}{1 - R_j^2}
$$

$\text{VIF} > 5$ to $10$ means the coefficient's variance is inflated by collinearity. $\text{SE}(\hat{\beta}_j)$ grows by $\sqrt{\text{VIF}_j}$.

- **Heteroskedasticity:** $\text{Var}(\varepsilon_i)$ not constant. Point estimates stay unbiased but standard errors are wrong; use robust (sandwich) SEs, a transform, or weighted least squares.

## 5. Model selection: AIC, BIC, cross-validation

With $k$ estimated parameters and maximised likelihood $\hat{L}$:

$$
\text{AIC} = 2k - 2\ln\hat{L} \qquad \text{BIC} = k\ln n - 2\ln\hat{L}
$$

For Gaussian linear regression $-2\ln\hat{L} = n\ln(\text{RSS}/n) + \text{const}$, so AIC is $n\ln(\text{RSS}/n) + 2k$. Lower is better. BIC's penalty grows with $n$, so it picks smaller models. Mallows' $C_p = \frac{1}{n}(\text{RSS} + 2k\hat{\sigma}^2)$ is the same idea.

K-fold cross-validation estimate of test error:

$$
\text{CV}_{(K)} = \frac{1}{K}\sum_{k=1}^{K} \text{MSE}_k
$$

Stepwise selection (forward, backward, both) searches subsets with AIC or CV as the score. Because it tries many models, the in-sample p-values of the winner are optimistic.

## 6. Gradient descent

For a differentiable cost $J(\theta)$, step against the gradient:

$$
\theta_{t+1} = \theta_t - \alpha \nabla_\theta J(\theta_t)
$$

- For MSE, $J = \frac{1}{2n}\lVert X\theta - y\rVert^2$ and $\nabla J = \frac{1}{n}X^\top(X\theta - y)$.
- **Batch** uses all rows per step, **stochastic** one row, **mini-batch** a few dozen to a few hundred. Noise in SGD helps escape flat regions and makes each step cheap.
- **Learning rate:** too large diverges, too small crawls. For convex quadratics, convergence needs $\alpha < 2/\lambda_{\max}(X^\top X / n)$, which is why unscaled features (large eigenvalue spread) slow GD down.
- **Convexity:** MSE for linear regression and log loss for logistic regression are convex, so any local minimum is global.
- **Momentum / Adam** keep a running average of gradients (and squared gradients) to smooth and rescale steps.

## 7. Cost functions

| Loss | Formula (one row) | Used by | Property |
|---|---|---|---|
| Squared (MSE) | $(y - \hat{y})^2$ | linear regression, GBM regression | penalises big errors, mean-seeking |
| Absolute (MAE) | $\lvert y - \hat{y} \rvert$ | robust regression | median-seeking, robust to outliers |
| Huber | quadratic within $\delta$, linear outside | robust regression, GBM | compromise of MSE and MAE |
| Log loss | $-[y\ln\hat{p} + (1-y)\ln(1-\hat{p})]$ | logistic regression, boosting | punishes confident wrong answers |
| Hinge | $\max(0,\ 1 - y f(x))$, $y \in \{-1,+1\}$ | SVM | zero loss beyond the margin |
| Exponential | $e^{-y f(x)}$ | AdaBoost | heavy weight on misclassified rows |
| Gini / entropy | impurity of a node | decision trees | split criterion, not a global loss |

## 8. Logistic regression: sigmoid, odds, log loss

Logistic regression is a **generalized linear model** with a logit link. The linear predictor $z = w^\top x$ models the log-odds:

$$
\ln\frac{p}{1-p} = w^\top x \qquad\Longleftrightarrow\qquad p = \sigma(z) = \frac{1}{1 + e^{-z}}
$$

- **Odds** $= p/(1-p)$. Raising $x_j$ by one unit multiplies the odds by $e^{w_j}$, the **odds ratio**.
- **Sigmoid derivative:** $\sigma'(z) = \sigma(z)(1 - \sigma(z))$, which makes the gradient below so clean.
- **Likelihood and log loss** (negative mean log-likelihood):

$$
J(w) = -\frac{1}{n}\sum_{i=1}^{n}\big[y_i \ln \hat{p}_i + (1 - y_i)\ln(1 - \hat{p}_i)\big]
\qquad
\nabla_w J = \frac{1}{n}X^\top(\hat{p} - y)
$$

- No closed form: fit by Newton's method / iteratively reweighted least squares (what statsmodels does) or gradient descent.
- **Deviance** $= -2\ln\hat{L}$ plays the role RSS plays in linear regression; AIC uses it.
- **Why not MSE with a sigmoid?** The cost becomes non-convex and gradients vanish when the model is confidently wrong.
- **Softmax** for $K$ classes: $p_k = \dfrac{e^{z_k}}{\sum_j e^{z_j}}$ with cross-entropy loss $-\sum_k y_k \ln p_k$.
- Other GLMs swap the link and family: Poisson regression uses $\ln \mu = w^\top x$ for counts.

## 9. Regularization: L2, L1, elastic net

$$
\text{Ridge: } \min_w \lVert y - Xw\rVert_2^2 + \lambda\lVert w\rVert_2^2
\qquad
\text{Lasso: } \min_w \tfrac{1}{2n}\lVert y - Xw\rVert_2^2 + \lambda\lVert w\rVert_1
$$

- **Ridge closed form:** $\hat{w} = (X^\top X + \lambda I)^{-1}X^\top y$. Adding $\lambda I$ makes the matrix invertible even under collinearity and shrinks all weights toward zero.
- **Lasso** has no closed form. With orthonormal features its solution is soft-thresholding, $\hat{w}_j = \text{sign}(z_j)\max(\lvert z_j\rvert - \lambda, 0)$, which sets small weights exactly to zero (feature selection). Geometrically the L1 ball has corners on the axes.
- **Elastic net:** $\lambda\big[\alpha\lVert w\rVert_1 + \tfrac{1-\alpha}{2}\lVert w\rVert_2^2\big]$ keeps groups of correlated features together.
- **Bayesian view:** ridge is a Gaussian prior on $w$, lasso a Laplace prior; $\lambda$ is the prior's precision.
- Do not penalise the intercept, and standardize features first because the penalty depends on units.
- In sklearn, logistic regression's $C = 1/\lambda$ (scikit-learn 1.10 deprecates `C` in favour of `alpha` $= 1/C$). XGBoost's `lambda` (L2) and `alpha` (L1) penalise leaf weights (§13).

## 10. Naive Bayes and discriminant analysis

**Bayes' rule** for class $c$ and features $x$:

$$
P(c \mid x) = \frac{P(x \mid c)\,P(c)}{P(x)} \;\propto\; P(c)\prod_{j=1}^{p} P(x_j \mid c) \quad \text{(naive: features independent given } c\text{)}
$$

- Work in logs to avoid underflow: $\hat{c} = \arg\max_c \big[\ln P(c) + \sum_j \ln P(x_j \mid c)\big]$.
- **Laplace smoothing:** $P(x_j = v \mid c) = \dfrac{\text{count}(v, c) + \alpha}{\text{count}(c) + \alpha V}$ where $V$ is the number of levels.
- **Numeric predictors:** bin them (book) or assume a per-class normal density (Gaussian NB).

**Linear discriminant analysis (Fisher):** find the direction $w$ that maximises between-class separation relative to within-class spread:

$$
\max_w \frac{(w^\top \mu_1 - w^\top \mu_0)^2}{w^\top S_W w} \quad\Longrightarrow\quad w \propto S_W^{-1}(\mu_1 - \mu_0)
$$

- $S_W$ is the pooled within-class covariance. Under equal class covariances the Bayes rule becomes the linear discriminant score $\delta_c(x) = x^\top\Sigma^{-1}\mu_c - \tfrac{1}{2}\mu_c^\top\Sigma^{-1}\mu_c + \ln\pi_c$.
- **QDA** gives each class its own covariance, so the boundary is quadratic.

## 11. Distances and scaling

| Distance | Formula | When |
|---|---|---|
| Euclidean | $\sqrt{\sum_j (a_j - b_j)^2}$ | default for scaled numeric data |
| Manhattan | $\sum_j \lvert a_j - b_j \rvert$ | grid-like moves, more robust to one big gap |
| Minkowski | $\big(\sum_j \lvert a_j - b_j\rvert^q\big)^{1/q}$ | $q=1$ Manhattan, $q=2$ Euclidean |
| Cosine distance | $1 - \dfrac{a^\top b}{\lVert a\rVert\lVert b\rVert}$ | text and embeddings, direction not size |
| Hamming | count of positions that differ | binary or categorical strings |

**Mahalanobis distance** accounts for correlation and scale through the covariance matrix $S$:

$$
d_M(a, b) = \sqrt{(a - b)^\top S^{-1}(a - b)}
$$

With $S = I$ it is Euclidean; with diagonal $S$ it is Euclidean on standardized data.

**Gower distance** for mixed data averages per-feature distances in $[0, 1]$: $\lvert a_j - b_j\rvert / \text{range}_j$ for numeric, $0/1$ mismatch for categorical:

$$
d_G(a, b) = \frac{1}{p}\sum_{j=1}^{p} d_j(a_j, b_j)
$$

**Scaling:** z-score $z = (x - \bar{x})/s$; min-max $(x - \min)/(\max - \min)$. Distance-based methods (KNN, K-means, hierarchical, PCA, SVM) need it; trees do not.

## 12. Decision trees: entropy, Gini, pruning

For a node with class proportions $p_1, \dots, p_K$:

$$
\text{Gini} = 1 - \sum_{k} p_k^2 \qquad \text{Entropy} = -\sum_k p_k \log_2 p_k
$$

- Both are 0 for a pure node and largest at a uniform mix (Gini 0.5, entropy 1 bit for two classes). The book also mentions misclassification error $1 - \max_k p_k$, which is too insensitive to pick splits.
- **Split choice:** maximise the impurity decrease (information gain)

$$
\Delta I = I(\text{parent}) - \frac{n_L}{n} I(L) - \frac{n_R}{n} I(R)
$$

- **Regression trees** use variance (MSE) as impurity; a leaf predicts the mean of its rows.
- **Cost-complexity pruning:** minimise $R_\alpha(T) = R(T) + \alpha\lvert T\rvert$ where $\lvert T\rvert$ is the number of leaves. sklearn's `ccp_alpha` is this $\alpha$ (R's `cp` is the scaled version); choose it by CV.

## 13. Ensembles: bagging, AdaBoost, gradient boosting, XGBoost

**Why averaging helps.** For $B$ models each with variance $\sigma^2$ and pairwise correlation $\rho$:

$$
\text{Var}\Big(\frac{1}{B}\sum_{b=1}^B \hat{f}_b\Big) = \rho\sigma^2 + \frac{1 - \rho}{B}\sigma^2
$$

Bagging kills the second term; random forests also cut $\rho$ by sampling $m \approx \sqrt{p}$ features per split (classification) or $p/3$ (regression). A bootstrap sample leaves out about $(1 - 1/n)^n \to e^{-1} \approx 36.8\%$ of rows, the **out-of-bag** set.

**AdaBoost** (labels $\pm 1$): with weighted error $\varepsilon_m$ of weak learner $h_m$,

$$
\alpha_m = \tfrac{1}{2}\ln\frac{1 - \varepsilon_m}{\varepsilon_m}
\qquad
w_i \leftarrow w_i\, e^{-\alpha_m y_i h_m(x_i)}
\qquad
F(x) = \text{sign}\Big(\sum_m \alpha_m h_m(x)\Big)
$$

**Gradient boosting** fits each new tree to the negative gradient of the loss (pseudo-residuals) and adds it with shrinkage $\nu$:

$$
r_{im} = -\left.\frac{\partial L(y_i, F(x_i))}{\partial F(x_i)}\right|_{F = F_{m-1}}
\qquad
F_m(x) = F_{m-1}(x) + \nu\, h_m(x)
$$

For squared loss the pseudo-residual is just $y_i - F_{m-1}(x_i)$. **Stochastic** gradient boosting fits each tree on a random subsample of rows.

**XGBoost objective** adds a penalty on tree complexity, with $T$ leaves and leaf weights $w_j$:

$$
\mathcal{L} = \sum_i L(y_i, \hat{y}_i) + \sum_m \Big(\gamma T_m + \tfrac{1}{2}\lambda \lVert w^{(m)}\rVert_2^2 + \alpha \lVert w^{(m)}\rVert_1\Big)
$$

Using a second-order Taylor expansion with gradient sums $G_j$ and Hessian sums $H_j$ in leaf $j$ (and $\alpha = 0$), the optimal leaf weight and the gain of a split are:

$$
w_j^* = -\frac{G_j}{H_j + \lambda}
\qquad
\text{Gain} = \frac{1}{2}\left[\frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{(G_L + G_R)^2}{H_L + H_R + \lambda}\right] - \gamma
$$

Book hyperparameters: `eta` (shrinkage $\nu$), `subsample`, `colsample_bytree`, `max_depth`, `nrounds`, `lambda`, `alpha`.

## 14. SVM margins and kernels

SVM is not covered in this book; it is here because the repo's [SVM note](../notes/07-svm.md) needs it.

Hyperplane $w^\top x + b = 0$, labels $y_i \in \{-1, +1\}$. The distance from a point to the plane is $\lvert w^\top x + b\rvert / \lVert w\rVert$, so with the scaling $y_i(w^\top x_i + b) \ge 1$ the margin width is $2/\lVert w\rVert$.

**Hard margin:** $\min_{w,b} \tfrac{1}{2}\lVert w\rVert^2$ subject to $y_i(w^\top x_i + b) \ge 1$.

**Soft margin** with slack $\xi_i$, equivalently hinge loss plus L2 penalty:

$$
\min_{w,b,\xi}\ \tfrac{1}{2}\lVert w\rVert^2 + C\sum_i \xi_i \quad \text{s.t. } y_i(w^\top x_i + b) \ge 1 - \xi_i,\ \xi_i \ge 0
\;\;\Longleftrightarrow\;\;
\min_{w,b}\ \tfrac{1}{2}\lVert w\rVert^2 + C\sum_i \max\big(0, 1 - y_i(w^\top x_i + b)\big)
$$

- **Dual:** $\max_\alpha \sum_i \alpha_i - \tfrac{1}{2}\sum_{i,j}\alpha_i\alpha_j y_i y_j\, x_i^\top x_j$ with $0 \le \alpha_i \le C$ and $\sum_i \alpha_i y_i = 0$. Only support vectors have $\alpha_i > 0$, and $w = \sum_i \alpha_i y_i x_i$.
- **Kernel trick:** replace $x_i^\top x_j$ with $K(x_i, x_j)$. RBF: $K(a, b) = \exp(-\gamma\lVert a - b\rVert^2)$; polynomial: $(a^\top b + c)^d$.
- Large $C$ means a narrow margin with few violations (low bias, high variance).

## 15. PCA: covariance, eigenvectors, SVD

Centre (usually standardize) the data to $Z$. The sample covariance matrix is

$$
S = \frac{1}{n-1} Z^\top Z, \qquad S v_k = \lambda_k v_k,\quad \lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_p \ge 0
$$

- The **loadings** $v_k$ are the principal directions (unit vectors, mutually orthogonal). The **scores** are $t_k = Z v_k$, and $\text{Var}(t_k) = \lambda_k$.
- PC1 solves $\max_{\lVert v\rVert = 1} v^\top S v$: the direction of greatest variance. Each next PC does the same subject to being orthogonal to the earlier ones.
- **Explained variance ratio:** $\lambda_k / \sum_j \lambda_j$. A scree plot of $\lambda_k$ shows where to stop.
- **Via SVD:** $Z = U\Sigma V^\top$ gives $V$ as the loadings and $\lambda_k = \sigma_k^2/(n-1)$. Scores are $U\Sigma$.
- **Reconstruction** from the first $q$ components: $\hat{Z} = Z V_q V_q^\top$, the best rank-$q$ approximation in squared error.
- PCA on standardized data is PCA on the correlation matrix. Without scaling, the column with the largest variance dominates PC1. Loadings are only defined up to sign.

## 16. Clustering: K-means, linkage, Gaussian mixtures

**K-means** minimises the within-cluster sum of squares:

$$
\min_{C_1,\dots,C_K} \sum_{k=1}^{K}\sum_{i \in C_k}\lVert x_i - \mu_k\rVert^2, \qquad \mu_k = \frac{1}{\lvert C_k\rvert}\sum_{i\in C_k} x_i
$$

Lloyd's algorithm alternates assign (nearest centroid) and update (mean). Each step cannot increase the objective, so it converges, but only to a local minimum; use several starts (`n_init`) and k-means++ seeding.

**Silhouette** for row $i$, with $a(i)$ the mean distance to its own cluster and $b(i)$ the mean distance to the nearest other cluster: $s(i) = \dfrac{b(i) - a(i)}{\max(a(i), b(i))} \in [-1, 1]$.

**Hierarchical linkage** (distance between clusters $A$ and $B$): single $= \min d(a, b)$; complete $= \max d(a, b)$; average $=$ mean of all $d(a, b)$; Ward $=$ increase in within-cluster SS from merging, $\dfrac{\lvert A\rvert\lvert B\rvert}{\lvert A\rvert + \lvert B\rvert}\lVert\mu_A - \mu_B\rVert^2$.

**Gaussian mixture (model-based clustering):**

$$
p(x) = \sum_{k=1}^{K}\pi_k\,\mathcal{N}(x \mid \mu_k, \Sigma_k)
$$

Fit by EM: the E-step computes responsibilities $\gamma_{ik} = \dfrac{\pi_k\mathcal{N}(x_i \mid \mu_k,\Sigma_k)}{\sum_j \pi_j\mathcal{N}(x_i \mid \mu_j,\Sigma_j)}$; the M-step re-estimates $\pi_k, \mu_k, \Sigma_k$ with those weights. Choose $K$ and the covariance shape by BIC (§5). K-means is the limit of a GMM with equal spherical covariances and hard assignments.

## 17. Evaluation metrics

From the confusion matrix (TP, FP, TN, FN):

$$
\text{Precision} = \frac{TP}{TP + FP} \quad
\text{Recall (sensitivity, TPR)} = \frac{TP}{TP + FN} \quad
\text{Specificity (TNR)} = \frac{TN}{TN + FP} \quad
\text{FPR} = 1 - \text{Specificity}
$$

$$
F_1 = \frac{2\,\text{Precision}\cdot\text{Recall}}{\text{Precision} + \text{Recall}} \qquad
F_\beta = (1 + \beta^2)\frac{\text{Precision}\cdot\text{Recall}}{\beta^2\,\text{Precision} + \text{Recall}} \qquad
\text{Accuracy} = \frac{TP + TN}{n}
$$

- **ROC curve:** TPR against FPR as the threshold sweeps. **AUC** equals the probability that a random positive scores above a random negative (Mann–Whitney): $\text{AUC} = P(\hat{s}^{+} > \hat{s}^{-})$.
- **Lift** in the top fraction $q$ of scored records $= \dfrac{\text{response rate in top } q}{\text{overall response rate}}$. Cumulative gains plot the share of all 1s captured.
- **Log loss** (§8) and **Brier score** $\frac{1}{n}\sum(\hat{p}_i - y_i)^2$ score the probabilities themselves (calibration plus sharpness).
- **Regression:** $\text{MAE} = \frac{1}{n}\sum\lvert y - \hat{y}\rvert$, RMSE and $R^2$ (§3), and MAPE $= \frac{100}{n}\sum\lvert (y - \hat{y})/y\rvert$ (undefined at $y = 0$).
- **Expected cost** for threshold choice: $\text{cost} = c_{FP}\,FP + c_{FN}\,FN$; with calibrated probabilities the cost-optimal threshold is $c_{FP}/(c_{FP} + c_{FN})$.

## 18. Bias–variance decomposition

For $y = f(x) + \varepsilon$ with $\text{Var}(\varepsilon) = \sigma^2$, the expected squared error of a fitted model at $x_0$, averaged over training sets, is

$$
\mathbb{E}\big[(y_0 - \hat{f}(x_0))^2\big] = \underbrace{\big(\mathbb{E}[\hat{f}(x_0)] - f(x_0)\big)^2}_{\text{bias}^2} + \underbrace{\text{Var}\big(\hat{f}(x_0)\big)}_{\text{variance}} + \underbrace{\sigma^2}_{\text{irreducible}}
$$

KNN with small $K$, deep trees and high-degree polynomials have low bias and high variance; large $K$, shallow trees and heavy regularization the reverse. Bagging reduces variance; boosting mainly reduces bias. See [`code/14_bias_variance_and_resampling.py`](../code/14_bias_variance_and_resampling.py).

## 19. Resampling: bootstrap and cross-validation

- **Bootstrap:** draw $n$ rows with replacement $B$ times, recompute the statistic $\hat{\theta}^{*b}$, and use the spread. Percentile CI: the $\alpha/2$ and $1 - \alpha/2$ quantiles of $\hat{\theta}^{*}$. Bootstrap SE: $\sqrt{\frac{1}{B-1}\sum_b(\hat{\theta}^{*b} - \bar{\theta}^{*})^2}$.
- A given row appears in a bootstrap sample with probability $1 - (1 - 1/n)^n \approx 0.632$.
- **K-fold CV** trades bias (smaller training sets when $K$ is small) against variance and cost (large $K$). $K = 5$ or $10$ is the usual compromise; LOOCV is $K = n$.
- **Permutation (target-shuffling) test:** refit on shuffled $y$ many times to get the null distribution of a score; the p-value is the share of shuffled scores at least as good as the real one.
- Nested CV (an inner loop for tuning, an outer loop for scoring) keeps hyperparameter search from leaking into the reported error.

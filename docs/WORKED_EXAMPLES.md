# Worked numerical examples

Small problems you can do by hand, in the style interviewers use. Every number below was computed and then re-checked by [`code/20_worked_examples.py`](../code/20_worked_examples.py), which asserts the hand result against scikit-learn where a library equivalent exists. Related theory: [ML_MATH.md](ML_MATH.md). Sources: the algorithms of *Practical Statistics for Data Scientists* ch. 4–7 plus the A/B and power material of ch. 3 (examples are mine, not the book's).

## Contents

1. [Least squares, R-squared, standard errors, intervals, leverage](#1-least-squares-r-squared-standard-errors-intervals-leverage)
2. [Logistic regression: probability, log loss, one gradient step](#2-logistic-regression-probability-log-loss-one-gradient-step)
3. [Choosing a tree split with Gini and entropy](#3-choosing-a-tree-split-with-gini-and-entropy)
4. [KNN with and without scaling](#4-knn-with-and-without-scaling)
5. [Naive Bayes with Laplace smoothing](#5-naive-bayes-with-laplace-smoothing)
6. [PCA of a 2-by-2 covariance matrix](#6-pca-of-a-2-by-2-covariance-matrix)
7. [K-means by hand](#7-k-means-by-hand)
8. [Confusion matrix, F1 and AUC](#8-confusion-matrix-f1-and-auc)
9. [AdaBoost: one round](#9-adaboost-one-round)
10. [Gradient boosting: one round on squared loss](#10-gradient-boosting-one-round-on-squared-loss)
11. [Ridge shrinkage](#11-ridge-shrinkage)
12. [Variance of a bagged ensemble](#12-variance-of-a-bagged-ensemble)
13. [Correcting probabilities after undersampling](#13-correcting-probabilities-after-undersampling)
14. [Cost-based cutoff](#14-cost-based-cutoff)
15. [A/B test z-test and sample size](#15-ab-test-z-test-and-sample-size)

## 1. Least squares, R-squared, standard errors, intervals, leverage

Data: $x = (1,2,3,4,5)$, $y = (2,4,5,4,5)$.

**Sums.** $\bar{x} = 3$, $\bar{y} = 4$, $S_{xy} = \sum (x_i - \bar{x})(y_i - \bar{y}) = 6$, $S_{xx} = \sum (x_i - \bar{x})^2 = 10$.

**Coefficients.** $\hat{b}_1 = S_{xy}/S_{xx} = 0.6$ and $\hat{b}_0 = \bar{y} - \hat{b}_1\bar{x} = 4 - 1.8 = 2.2$.

**Same answer from the normal equations.** With a column of ones, $X^\top X = \begin{pmatrix}5 & 15\\ 15 & 55\end{pmatrix}$ and $X^\top y = \begin{pmatrix}20\\ 66\end{pmatrix}$. The determinant is $5\cdot 55 - 15^2 = 50$, so

$$
\hat{\beta} = \frac{1}{50}\begin{pmatrix}55 & -15\\ -15 & 5\end{pmatrix}\begin{pmatrix}20\\ 66\end{pmatrix} = \frac{1}{50}\begin{pmatrix}1100 - 990\\ -300 + 330\end{pmatrix} = \begin{pmatrix}2.2\\ 0.6\end{pmatrix}.
$$

**Fit.** Fitted values $2.8, 3.4, 4.0, 4.6, 5.2$; residuals $-0.8, 0.6, 1.0, -0.6, -0.2$ (they sum to 0, as they must with an intercept).

| Quantity | Calculation | Value |
|---|---|---|
| RSS | $0.64 + 0.36 + 1.00 + 0.36 + 0.04$ | 2.4 |
| TSS | $4 + 0 + 1 + 0 + 1$ | 6 |
| $R^2$ | $1 - 2.4/6$ | 0.60 |
| RMSE | $\sqrt{2.4/5}$ | 0.693 |
| RSE | $\sqrt{2.4/(5-2)}$ | 0.894 |
| $\text{SE}(\hat{b}_1)$ | $\text{RSE}/\sqrt{S_{xx}} = 0.894/3.162$ | 0.283 |
| $t$ for the slope | $0.6/0.283$ | 2.12 |

With 3 degrees of freedom the 5% two-sided critical value is $t = 3.182$, so $t = 2.12$ is **not** significant. 95% CI for the slope: $0.6 \pm 3.182 \times 0.283 = (-0.30,\ 1.50)$.

**Prediction at $x_0 = 6$:** $\hat{y}_0 = 2.2 + 0.6 \times 6 = 5.8$.

- Mean-response CI half-width: $3.182 \times 0.894\sqrt{1/5 + (6-3)^2/10} = 3.182 \times 0.894 \times 1.049 = 2.99$.
- Prediction-interval half-width adds the noise term: $3.182 \times 0.894\sqrt{1 + 1/5 + 0.9} = 3.182 \times 0.894 \times 1.449 = 4.12$.
- So CI $\approx (2.8, 8.8)$ and PI $\approx (1.7, 9.9)$. Also $x_0 = 6$ lies outside the data (extrapolation), which is why the intervals are so wide.

**Leverage** $h_{ii} = 1/n + (x_i - \bar{x})^2/S_{xx} = (0.6,\ 0.3,\ 0.2,\ 0.3,\ 0.6)$; they sum to $p = 2$ (the number of parameters). The end points have the most leverage.

**Cook's distance for row 1.** Standardized residual $r_1 = e_1/(\text{RSE}\sqrt{1 - h_{11}}) = -0.8/(0.894 \times 0.632) = -1.41$. Then

$$
D_1 = \frac{r_1^2}{p}\cdot\frac{h_{11}}{1 - h_{11}} = \frac{2.0}{2}\cdot\frac{0.6}{0.4} = 1.5,
$$

which exceeds the rule-of-thumb cutoff $4/(n - k - 1) = 4/3 = 1.33$ (here $k = 1$ predictor). With only five rows, every point is influential, so treat the cutoff as a prompt to look, not a verdict.

## 2. Logistic regression: probability, log loss, one gradient step

Model $\text{logit}(p) = -4 + 1\cdot x$ and data $x = (2,3,5,6)$, $y = (0,0,1,1)$.

| $x$ | $z = -4 + x$ | $p = 1/(1 + e^{-z})$ | $y$ | loss term |
|---|---|---|---|---|
| 2 | −2 | 0.1192 | 0 | $-\ln(1 - 0.1192) = 0.1269$ |
| 3 | −1 | 0.2689 | 0 | $-\ln(1 - 0.2689) = 0.3133$ |
| 5 | 1 | 0.7311 | 1 | $-\ln 0.7311 = 0.3133$ |
| 6 | 2 | 0.8808 | 1 | $-\ln 0.8808 = 0.1269$ |

Log loss $= (0.1269 + 0.3133 + 0.3133 + 0.1269)/4 = 0.2201$.

**Odds and odds ratio.** At $x = 5$ the odds are $p/(1-p) = e^{1} = 2.718$. Each extra unit of $x$ multiplies the odds by $e^{1} = 2.718$.

**Gradient** $\nabla J = \frac{1}{n}X^\top(\hat{p} - y)$:

$$
\frac{\partial J}{\partial w_0} = \frac{0.1192 + 0.2689 - 0.2689 - 0.1192}{4} = 0, \qquad
\frac{\partial J}{\partial w_1} = \frac{0.1192(2) + 0.2689(3) - 0.2689(5) - 0.1192(6)}{4} = -0.2537.
$$

One step with $\alpha = 0.1$: $w_1 \leftarrow 1 + 0.1 \times 0.2537 = 1.0254$ and $w_0$ is unchanged. The data are separable around $x = 4$, so the unpenalized optimum pushes $w_1$ upward without bound; that is why sklearn adds L2 by default.

## 3. Choosing a tree split with Gini and entropy

Ten rows with feature values and classes:

| class 0 | $x$ = 1, 2, 3, 4, 8 |
|---|---|
| class 1 | $x$ = 6, 7, 9, 10, 11 |

Root: $p = (0.5, 0.5)$, so Gini $= 1 - 0.25 - 0.25 = 0.5$ and entropy $= 1$ bit.

Candidate split $x \le 5$ (midpoint of 4 and 6):

- Left: 4 rows, all class 0. Gini $= 0$, entropy $= 0$.
- Right: 6 rows, 1 of class 0 and 5 of class 1. Gini $= 1 - (1/6)^2 - (5/6)^2 = 10/36 = 0.278$; entropy $= -(\tfrac16\log_2\tfrac16 + \tfrac56\log_2\tfrac56) = 0.431 + 0.219 = 0.650$.

Weighted Gini $= 0.4\times 0 + 0.6\times 0.278 = 0.167$, so the Gini decrease is $0.5 - 0.167 = 0.333$.
Information gain $= 1 - (0.4\times 0 + 0.6\times 0.650) = 0.610$ bits.

This is the best of the 9 midpoints, and sklearn's stump picks the same threshold. The remaining impurity comes from the point at $x = 8$, which a deeper tree would carve out; that is how a fully grown tree overfits.

## 4. KNN with and without scaling

Rows (age, income): $A = (25, 40000)$ class 0, $B = (30, 42000)$ class 0, $C = (60, 41000)$ class 1, $D = (62, 90000)$ class 1. New person $q = (28, 41000)$.

**Raw Euclidean distances.** To $A$: $\sqrt{3^2 + 1000^2} = 1000.0$. To $B$: $\sqrt{2^2 + 1000^2} = 1000.0$. To $C$: $\sqrt{32^2 + 0^2} = 32.0$. To $D$: about 49,000. The nearest neighbour is $C$ (class 1) even though $q$ is 32 years younger: income's scale swamped age.

**After standardizing** (column standard deviations: age 19.5, income 24,514) the distances are 0.16, 0.11, 1.64 and 2.65. The nearest neighbour is now $B$ (class 0), which is the sensible answer.

## 5. Naive Bayes with Laplace smoothing

Eight rows with two binary features, four of each class:

| class | rows $(f_1, f_2)$ | $P(f_1{=}1\mid c)$ | $P(f_2{=}1\mid c)$ |
|---|---|---|---|
| 1 | (1,1), (1,0), (1,1), (0,1) | 3/4 | 3/4 |
| 0 | (0,0), (0,0), (1,0), (0,1) | 1/4 | 1/4 |

Priors are 0.5 each. For $x = (1,1)$:

$$
\text{score}_1 = 0.5 \times 0.75 \times 0.75 = 0.28125, \quad
\text{score}_0 = 0.5 \times 0.25 \times 0.25 = 0.03125, \quad
P(1 \mid x) = \frac{0.28125}{0.28125 + 0.03125} = 0.90.
$$

The denominator $P(x)$ is just the sum of the scores. With Laplace smoothing ($\alpha = 1$, two levels) the class-0 estimate for $f_1{=}1$ becomes $(1 + 1)/(4 + 2) = 0.333$ instead of 0.25, which prevents zero probabilities for combinations never seen.

## 6. PCA of a 2-by-2 covariance matrix

Points $(2,1), (4,3), (6,5), (8,8), (10,8)$. Means $(6, 5)$. Centred: $(-4,-4), (-2,-2), (0,0), (2,3), (4,3)$.

$$
S = \frac{1}{4}\begin{pmatrix} 40 & 38\\ 38 & 38\end{pmatrix} = \begin{pmatrix} 10 & 9.5\\ 9.5 & 9.5\end{pmatrix}.
$$

Eigenvalues solve $\lambda^2 - \text{tr}(S)\lambda + \det S = 0$ with $\text{tr} = 19.5$ and $\det = 95 - 90.25 = 4.75$:

$$
\lambda = \frac{19.5 \pm \sqrt{19.5^2 - 4 \times 4.75}}{2} = \frac{19.5 \pm 19.007}{2} \;\Rightarrow\; \lambda_1 = 19.25,\ \lambda_2 = 0.247.
$$

PC1 explains $19.25/19.5 = 98.7\%$ of the variance, and its direction is $(0.716, 0.698)$, almost the 45° diagonal. One coordinate along PC1 describes these points nearly as well as two original coordinates.

## 7. K-means by hand

Points: $(1,1), (1.5,2), (3,4), (5,7), (3.5,5), (4.5,5), (3.5,4.5)$. Start with centroids $(1,1)$ and $(5,7)$.

| Iteration | Assignment (cluster of each point in order) | New centroids | WSS |
|---|---|---|---|
| 1 | 0, 0, 0, 1, 1, 1, 1 | (1.833, 2.333), (4.125, 5.375) | 12.21 |
| 2 | 0, 0, 1, 1, 1, 1, 1 | (1.25, 1.5), (3.9, 5.1) | 8.53 |
| 3 | unchanged | unchanged | 8.53 (converged) |

In iteration 1 the point $(3,4)$ is exactly 3.61 from both starting centroids (a tie, broken toward cluster 0); once the centroids move, it switches to cluster 1. WSS never increases, which is why Lloyd's algorithm converges, though only to a local minimum.

## 8. Confusion matrix, F1 and AUC

Eight records, true labels $(1,1,1,0,1,0,0,0)$ with scores $(0.9, 0.8, 0.6, 0.55, 0.4, 0.3, 0.2, 0.1)$. Cutoff 0.5.

| | predicted 1 | predicted 0 |
|---|---|---|
| actual 1 | TP = 3 | FN = 1 |
| actual 0 | FP = 1 | TN = 3 |

Precision $= 3/4$, recall $= 3/4$, specificity $= 3/4$, accuracy $= 6/8$, and $F_1 = 0.75$.

**AUC by counting pairs.** Positive scores: 0.9, 0.8, 0.6, 0.4. Negative scores: 0.55, 0.3, 0.2, 0.1. Count the (positive, negative) pairs where the positive scores higher: 0.9 wins 4, 0.8 wins 4, 0.6 wins 4, 0.4 wins 3 (it loses only to 0.55). Total $15/16 = 0.9375$. That is the probability definition of AUC.

## 9. AdaBoost: one round

Five rows with equal weights 0.2. The first stump misclassifies one row. Weighted error $\varepsilon = 0.2$.

$$
\alpha = \tfrac{1}{2}\ln\frac{1 - 0.2}{0.2} = \tfrac12\ln 4 = 0.693.
$$

The missed row's weight becomes $0.2\,e^{0.693} = 0.4$, each of the four others $0.2\,e^{-0.693} = 0.1$. They sum to 0.8, so normalise: the missed row gets $0.5$ and the others $0.125$ each. The next stump must now focus on that row.

## 10. Gradient boosting: one round on squared loss

Targets $y = (3, 5, 8, 12)$. Start with the mean: $F_0 = 7$. Residuals (the negative gradient of $\tfrac12(y - F)^2$): $(-4, -2, 1, 5)$.

A depth-1 tree splitting $\{3, 5\}$ from $\{8, 12\}$ has leaf means $-3$ and $+3$. With shrinkage $\nu = 0.5$:

$$
F_1 = 7 + 0.5\times(-3) = 5.5 \ (\text{rows 1–2}), \qquad F_1 = 7 + 0.5\times 3 = 8.5 \ (\text{rows 3–4}).
$$

Squared error falls from $16 + 4 + 1 + 25 = 46$ to $2.5^2 + 0.5^2 + 0.5^2 + 3.5^2 = 19$. The next round fits the new residuals $(-2.5, -0.5, -0.5, 3.5)$. A smaller $\nu$ takes smaller steps and needs more rounds, but generalises better.

## 11. Ridge shrinkage

On the data of example 1 (centred), the ridge slope is $S_{xy}/(S_{xx} + \lambda)$.

| $\lambda$ | 0 | 1 | 10 | 100 |
|---|---|---|---|---|
| slope | 0.600 | 0.545 | 0.300 | 0.055 |

Larger penalty, smaller slope, never exactly zero. Lasso, by contrast, sets the slope to exactly zero once its penalty is large enough.

## 12. Variance of a bagged ensemble

$\text{Var}(\bar{f}) = \rho\sigma^2 + \frac{1 - \rho}{B}\sigma^2$ with $B = 100$ trees:

| tree correlation $\rho$ | 0 | 0.3 | 0.7 |
|---|---|---|---|
| variance (units of $\sigma^2$) | 0.010 | 0.307 | 0.703 |

Averaging 100 trees removes almost all the variance only if the trees are nearly uncorrelated. That is why a random forest samples features at each split: it lowers $\rho$, the term that more trees cannot touch.

## 13. Correcting probabilities after undersampling

True positive rate $\pi = 1\%$. You undersample negatives so the training set is 50/50 (sampled prior $\pi_s = 0.5$). The model's output $q$ is on the 50/50 scale. Correct on the odds scale:

$$
\text{odds}_{\text{true}} = \frac{q}{1 - q}\cdot\frac{\pi/(1 - \pi)}{\pi_s/(1 - \pi_s)}.
$$

- Model says $q = 0.5$: odds $1 \times 0.0101 = 0.0101$, so $p = 1.0\%$. A 50% score at 50/50 sampling is just the base rate.
- Model says $q = 0.9$: odds $9 \times 0.0101 = 0.0909$, so $p = 8.3\%$. A "90% fraud" score is really about an 8% chance in production.

Ranking (AUC) is unchanged by this monotone correction; the probabilities, Brier score and expected-cost decisions are what improve ([`code/19`](../code/19_calibration_rare_class_and_uplift.py): mean predicted probability 0.221 raw vs 0.0137 corrected vs 0.0108 true).

## 14. Cost-based cutoff

A missed fraud costs $c_{FN} = 50$, a false alarm $c_{FP} = 1$. Flag a case when expected cost of not flagging exceeds the cost of flagging: $p\,c_{FN} > (1 - p)\,c_{FP}$, so flag when

$$
p > \frac{c_{FP}}{c_{FP} + c_{FN}} = \frac{1}{51} = 0.0196.
$$

This holds for **calibrated** probabilities. With a raw score the best cutoff must be found empirically (0.035 in the script), and the default 0.5 cutoff cost more than twice as much.

## 15. A/B test z-test and sample size

Arm A: 260 conversions of 5,000 (5.2%). Arm B: 310 of 5,000 (6.2%).

$$
\hat{p}_{\text{pool}} = \frac{570}{10000} = 0.057, \quad
\text{SE} = \sqrt{0.057 \times 0.943\left(\tfrac{1}{5000} + \tfrac{1}{5000}\right)} = 0.00464, \quad
z = \frac{0.010}{0.00464} = 2.16.
$$

Two-sided $p = 0.031$; a permutation test gives about 0.038. Significant at 5%, but not at 1%.

**Sample size to detect 5% → 6%** with $\alpha = 0.05$, power 0.8, per arm:

$$
n = \frac{(z_{\alpha/2} + z_{\beta})^2\,[p_1(1 - p_1) + p_2(1 - p_2)]}{(p_1 - p_2)^2} = \frac{(1.96 + 0.84)^2 \times 0.1039}{0.0001} \approx 8{,}155.
$$

Halving the effect (5% → 5.5%) needs about four times as many: 31,231 per arm. See [`code/16`](../code/16_sampling_leakage_experiments.py).

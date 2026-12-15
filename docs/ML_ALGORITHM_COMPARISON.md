# Algorithm comparison: when to use what

One-page decision aids for the algorithms in the repo, anchored on the book's chapters 4–7. Depth is in the linked notes; the maths is in [ML_MATH.md](ML_MATH.md).

## Choosing by problem

```mermaid
flowchart TD
    S[Start] --> L{Have labels?}
    L -->|no| U{Goal?}
    U -->|summarize / compress| PCA[PCA]
    U -->|group rows| CL{Data type and size}
    CL -->|numeric, large| KM[K-means]
    CL -->|mixed types| GW[Gower + hierarchical]
    CL -->|elliptical, need probabilities| GMM[Gaussian mixture, BIC]
    CL -->|arbitrary shape, noise| DB[DBSCAN]
    U -->|find odd rows| AN[Isolation forest, LOF,<br/>regression residuals]
    L -->|yes| T{Target type}
    T -->|number| RG{Need interpretability?}
    RG -->|yes| LR[Linear regression<br/>+ splines / ridge / lasso]
    RG -->|no| EN1[Random forest, boosting]
    T -->|class| CF{Need interpretability<br/>or probabilities?}
    CF -->|yes| LG[Logistic regression]
    CF -->|rules| TR[Decision tree]
    CF -->|accuracy first| EN2[Boosting, random forest]
    CF -->|tiny data, categorical| NB[Naive Bayes / LDA]
    CF -->|local structure| KN[KNN, as baseline or feature engine]
```

## Supervised algorithms side by side

| Algorithm | Best for | Key assumptions | Scaling needed? | Handles nonlinearity / interactions | Interpretability | Main failure mode | Main knob |
|---|---|---|---|---|---|---|---|
| [Linear regression](../notes/02-linear-regression.md) | explain or predict a number; baseline | linear in parameters; for inference: independent, homoscedastic, roughly normal errors | for GD and penalties | only if you add terms | high | outliers, collinearity, extrapolation | features, penalty |
| [Ridge / lasso / elastic net](../notes/03-regularization.md) | many or correlated predictors | linear | yes | no | high (lasso selects) | shrinks real effects | $\lambda$ (by CV) |
| [Logistic regression](../notes/04-logistic-regression.md) | probabilities, odds ratios, baselines | linear log-odds | for penalties | only if added | high | separation, nonlinearity, rare class | $C$ / $\lambda$, cutoff |
| [Naive Bayes](../notes/06-naive-bayes.md) | text, categoricals, tiny data | independence given class | no | no | medium | poor probabilities | smoothing $\alpha$ |
| [LDA / QDA](../notes/15-discriminant-analysis.md) | small data, roughly normal predictors | normal classes (LDA: shared covariance) | helpful | QDA: quadratic | medium | non-normal features | covariance shape |
| [KNN](../notes/05-knn.md) | local patterns; feature engine | similar rows have similar outcomes | **essential** | yes | medium | high dimension, slow scoring | $K$, metric |
| [SVM](../notes/07-svm.md) | medium-sized, clean, high-dimensional | margin separation | **essential** | via kernel | low | slow on big $n$, needs scaling | $C$, kernel, $\gamma$ |
| [Decision tree](../notes/08-decision-trees.md) | rules, mixed types, explanation | none | no | yes | high | overfits, unstable, no extrapolation | depth, leaf size, $\alpha$ |
| [Random forest](../notes/09-ensembles.md) | strong default on tabular data | none | no | yes | low (importance only) | memory, slow scoring, no extrapolation | features per split, leaf size |
| [Gradient boosting / XGBoost](../notes/09-ensembles.md) | top accuracy on tabular data | none | no | yes | low | overfits without regularization | $\nu$, rounds, depth, subsample, $\lambda$ |

## Bagging vs boosting

| | Bagging / random forest | Boosting |
|---|---|---|
| Training | parallel, independent bootstrap samples | sequential, each model fixes earlier errors |
| What it reduces | variance | bias first, then variance with shrinkage |
| Base learner | deep, low-bias trees | shallow trees (depth 2–6) |
| Overfitting with more rounds | no | yes: use early stopping |
| Tuning effort | low | higher |
| Noise sensitivity | robust | can chase noisy labels |
| Free validation | out-of-bag error | needs a validation set |

## Unsupervised algorithms side by side

| Algorithm | Needs $K$? | Cluster shape | Scale | Output | Notes |
|---|---|---|---|---|---|
| [K-means](../notes/10-clustering.md) | yes | round, similar size | large $n$ fine | hard labels, centroids | local optima; scale first |
| Hierarchical | no (cut the dendrogram) | depends on linkage | small to medium $n$ | tree | any distance, including Gower |
| [Gaussian mixture](../notes/16-model-based-clustering-and-mixed-data.md) | yes, chosen by BIC | elliptical | medium | soft probabilities | assumes normal clusters |
| DBSCAN | no ($\varepsilon$, min points) | arbitrary | medium | labels + noise | struggles with varied densities |
| [PCA](../notes/11-anomaly-and-pca.md) | components by scree | n/a | large | scores and loadings | numeric only; scale first |
| Correspondence analysis | components | n/a | small | map | categorical counterpart of PCA |

## Regularization knobs across families

| Family | Complexity knob | Penalty form |
|---|---|---|
| Linear / logistic | $\lambda$ (or $C$) | L2 squared weights, L1 absolute weights |
| KNN | $K$ | larger $K$ is smoother |
| Tree | depth, min leaf, $\alpha$ (cost-complexity) | cost per leaf |
| Random forest | features per split, leaf size | averaging, not a penalty |
| Boosting | $\nu$, rounds, depth, subsample | L1/L2 on leaf weights, $\gamma$ per split |
| GMM | number of components, covariance type | BIC |
| SVM | $C$, $\gamma$ | margin vs violations |

## Rule-of-thumb defaults

1. Start with a regularized linear/logistic baseline and a random forest.
2. If the forest is clearly better, try boosting with early stopping.
3. Use KNN or naive Bayes when you need a fast, simple second opinion.
4. Compare on the same CV folds and the same metric; report an interval, not one number.
5. Prefer the simpler model when scores are within noise.

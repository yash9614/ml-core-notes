# Visual diagrams

Five Mermaid diagrams for ideas that are easier to see than to read. GitHub renders Mermaid blocks directly. Each diagram is followed by the interview takeaway.

Related: [interview gotchas](INTERVIEW_GOTCHAS.md) · [overfitting and underfitting](notes/overfitting-underfitting.md) · [metrics and validation](notes/12-metrics-and-validation.md) · [ensembles](notes/09-ensembles.md) · [regularisation](notes/03-regularization.md).

## Contents

- [1. Bias–variance tradeoff and diagnostic flow](#1-biasvariance-tradeoff-and-diagnostic-flow)
- [2. ROC vs PR curve intuition and threshold movement](#2-roc-vs-pr-curve-intuition-and-threshold-movement)
- [3. Decision tree split and ensembles: bagging vs boosting](#3-decision-tree-split-and-ensembles-bagging-vs-boosting)
- [4. Train / validation / test split and leakage paths](#4-train--validation--test-split-and-leakage-paths)
- [5. Regularisation effect on coefficients: ridge vs lasso](#5-regularisation-effect-on-coefficients-ridge-vs-lasso)

## 1. Bias–variance tradeoff and diagnostic flow

```mermaid
flowchart TD
    A[Compare training error and validation error] --> B{Training error high?}
    B -- yes --> C{Validation error close to training error?}
    C -- yes --> D[Underfitting: high bias]
    C -- no --> E[Check for bugs, leakage or shift]
    B -- no --> F{Large gap to validation error?}
    F -- yes --> G[Overfitting: high variance]
    F -- no --> H[Good fit: confirm on test set]
    D --> D1[Add features or interactions]
    D --> D2[Use a more flexible model]
    D --> D3[Reduce regularisation]
    G --> G1[More data or augmentation]
    G --> G2[Regularise, prune or simplify]
    G --> G3[Bagging or early stopping]
```

**Takeaway.** Training error alone cannot diagnose the problem. Underfitting shows high error on both sets; overfitting shows low training error with a large validation gap. As model complexity grows, bias falls and variance rises; validation error is typically U-shaped, and the bottom of the U is the sweet spot.

## 2. ROC vs PR curve intuition and threshold movement

```mermaid
flowchart LR
    S[Model scores for each row] --> T{Threshold t}
    T -- score at least t --> PP[Predicted positive]
    T -- score below t --> PN[Predicted negative]
    PP --> TP[True positives]
    PP --> FP[False positives]
    PN --> FN[False negatives]
    PN --> TN[True negatives]
    TP --> ROC["ROC: TPR vs FPR"]
    FP --> ROC
    TN --> ROC
    FN --> ROC
    TP --> PR["PR: precision vs recall"]
    FP --> PR
    FN --> PR
    LOW[Lower t: more predicted positives, recall up, precision usually down] -.-> T
    HIGH[Raise t: fewer predicted positives, precision usually up, recall down] -.-> T
```

**Takeaway.** Each threshold gives one confusion matrix, hence one ROC point $(\text{FPR}, \text{TPR})$ and one PR point $(\text{recall}, \text{precision})$. Sweeping the threshold traces the curves. FPR uses the many negatives in its denominator, so on rare-positive problems ROC can look good while precision is poor; the PR curve shows that directly. The PR baseline is the positive prevalence; the ROC baseline is the diagonal.

## 3. Decision tree split and ensembles: bagging vs boosting

```mermaid
flowchart TD
    R["Root node: all training rows"] --> Q{"Best split: feature xj and threshold, largest impurity drop"}
    Q -- "xj at most t" --> L["Left child"]
    Q -- "xj above t" --> RR["Right child"]
    L --> LL["Leaf: majority class or mean"]
    RR --> RL["Leaf: majority class or mean"]

    subgraph BAG["Bagging / random forest: reduce variance"]
        B0[Training data] --> B1[Bootstrap sample 1] --> T1[Deep tree 1]
        B0 --> B2[Bootstrap sample 2] --> T2[Deep tree 2]
        B0 --> B3[Bootstrap sample B] --> T3[Deep tree B]
        T1 --> BV[Average or majority vote]
        T2 --> BV
        T3 --> BV
    end

    subgraph BOOST["Boosting: reduce bias"]
        G0[Initial prediction] --> H1[Shallow tree 1 on errors]
        H1 --> G1[Updated ensemble]
        G1 --> H2[Shallow tree 2 on remaining errors]
        H2 --> G2[Updated ensemble]
        G2 --> H3[Shallow tree M]
        H3 --> BS[Weighted sum with learning rate]
    end
```

**Takeaway.** A tree greedily picks the split with the largest impurity drop and repeats. Bagging trains deep trees independently in parallel on bootstrap samples and averages them. Boosting trains shallow trees sequentially, each fitted to the errors left by the previous ones, and adds them with a learning rate.

## 4. Train / validation / test split and leakage paths

```mermaid
flowchart TD
    D[Full dataset] --> S{Split first}
    S --> TR[Training set]
    S --> VA[Validation set]
    S --> TE["Test set: touch once at the end"]
    TR --> FIT["Fit preprocessing on training rows only"]
    FIT --> M[Fit model]
    M --> V[Score on validation set]
    V --> HP{Tune hyperparameters or threshold?}
    HP -- yes --> M
    HP -- no --> FINAL[Refit chosen pipeline on train plus validation]
    FINAL --> EVAL[Evaluate once on test set]
    VA --> V
    TE --> EVAL

    LEAK1["Leak 1: scaler, imputer or encoder fitted on all rows"] -.-> FIT
    LEAK2["Leak 2: feature selection using all rows and labels"] -.-> FIT
    LEAK3["Leak 3: tuning by test score"] -.-> TE
    LEAK4["Leak 4: target-derived or future features"] -.-> TR
```

**Takeaway.** Learned preprocessing belongs inside the training path. The validation set guides choices; the test set only reports. The dotted arrows are the common leakage paths: preprocessing fitted before the split, feature selection on all data, tuning on the test set, and features that contain the target or future information. See [gotchas](INTERVIEW_GOTCHAS.md#1-data-leakage).

## 5. Regularisation effect on coefficients: ridge vs lasso

```mermaid
flowchart LR
    OLS["OLS coefficients: large, unstable when features are correlated"] --> PEN{Add penalty}
    PEN -- "L2: lambda times sum of squared weights" --> RIDGE[Ridge]
    PEN -- "L1: lambda times sum of absolute weights" --> LASSO[Lasso]
    PEN -- "mix of L1 and L2" --> EN[Elastic Net]
    RIDGE --> R1[All weights shrink smoothly toward zero]
    RIDGE --> R2[Correlated features share weight]
    RIDGE --> R3[No exact zeros: keeps all features]
    LASSO --> L1[Some weights become exactly zero]
    LASSO --> L2[Feature selection]
    LASSO --> L3[Picks one of a correlated group]
    EN --> E1[Shrinks like ridge and selects like lasso]
    ALPHA["Larger lambda or alpha: more shrinkage, more bias, less variance"] -.-> PEN
```

**Takeaway.** Ridge shrinks every coefficient but keeps them all, which suits many small effects and correlated predictors. Lasso can set coefficients exactly to zero, which suits sparse signals, but it arbitrarily keeps one feature from a correlated group. Both need scaled features, and the strength is chosen by cross-validation.

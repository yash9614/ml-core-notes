# Ensembles

Source: codebasics ensemble exercises + Krish Naik materials (AdaBoost, Gradient Boosting, XGBoost).  
**Industrial relevance and intuition added.**

**Exercise notebook:** [ensemble_ex1_assignment.ipynb](09-ensembles/ensemble_ex1_assignment.ipynb)

## Bagging and Random Forests

Bagging fits the same model on bootstrap samples and averages them. Variance drops. Bias stays about the same.

A random forest is bagged trees plus a random subset of features at each split. The feature subset decorrelates the trees.

**Out-of-bag (OOB) evaluation**: each tree misses about a third of the rows. Score those rows with the trees that did not see them. A free estimate, not a substitute for a final holdout if you also tuned hyperparameters on OOB.

## Boosting – Intuition

Boosting builds models sequentially. Each new model focuses on the mistakes of the previous ones.

### AdaBoost

Each training sample starts with equal weight. After each weak learner (usually a shallow tree):
1. Compute the weighted error.
2. Give the learner a weight α = 0.5 × log((1 − err) / err). Better learners get higher weight.
3. Increase the weight of misclassified samples and decrease the weight of correctly classified ones.
4. Renormalize.

The final prediction is a weighted vote. AdaBoost is sensitive to label noise because noisy points keep receiving higher weight.

### Gradient Boosting

Fits the next tree to the negative gradient of the loss (residuals for squared error). Learning rate multiplies each tree’s contribution so many small steps beat one large step.

### XGBoost / LightGBM / CatBoost

Highly optimized gradient boosting with regularization, second-order information, missing-value handling, and fast training. The default strong baseline for most tabular problems in industry.

### Practical model comparison pattern

```python
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.metrics import classification_report, roc_auc_score

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
    "AdaBoost": AdaBoostClassifier(n_estimators=100, random_state=42)
}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
    print(f"\n{name}")
    print(classification_report(y_test, y_pred))
    if y_prob is not None:
        print(f"ROC-AUC: {roc_auc_score(y_test, y_prob):.3f}")
```

### RandomizedSearchCV pattern (from holiday package notebooks)

```python
from sklearn.model_selection import RandomizedSearchCV

param_dist = {
    "n_estimators": [100, 200, 500],
    "max_depth": [3, 5, 10, None],
    "min_samples_split": [2, 5, 10]
}

search = RandomizedSearchCV(
    RandomForestClassifier(random_state=42),
    param_distributions=param_dist,
    n_iter=20,
    cv=3,
    scoring="roc_auc",
    random_state=42,
    n_jobs=-1
)
search.fit(X_train, y_train)
print("Best params:", search.best_params_)
print("Best score:", search.best_score_)
```

## Industrial relevance

- **Gradient boosting (XGBoost / LightGBM / CatBoost) is the default strong baseline** for structured/tabular data in production and competitions.
- Random Forest is preferred when you need robustness, less tuning, and good feature importance with lower risk of overfitting.
- Single deep trees are rarely deployed alone; ensembles or shallow trees are preferred.
- Always use early stopping and proper cross-validation with boosting to avoid overfitting.
- Feature importance from tree ensembles is widely used; SHAP is preferred for rigorous explanations.
- In production: prefer fewer well-regularized trees for latency; monitor for data drift; retrain periodically.
- No scaling required for tree-based models.
- Always compare multiple models (including a simple baseline) before selecting the final one.

## From the book: Practical Statistics for Data Scientists, ch. 6

Book summary: [ch. 6 note](../docs/book_notes/practical_statistics_for_data_scientists/ch6-statistical-machine-learning.md).

- **Two kinds of variable importance:** accuracy drop when a variable is permuted, and total Gini decrease. Permutation importance is more trustworthy; impurity importance favours continuous and high-cardinality variables.
- **Random forest hyperparameters** in the book: predictors per split (`mtry`), minimum terminal node size (`nodesize`), maximum leaves (`maxnodes`).
- **XGBoost regularization:** `eta`, `subsample`, `colsample_bytree`, `max_depth`, and the L2/L1 penalties `lambda` / `alpha`. The book's example shows a heavily penalized model beating the default on holdout data.
- **Stochastic gradient boosting** (row subsampling per tree) is the general form the book recommends.
- [`code/10`](../code/10_trees_bagging_random_forest.py) compares a single tree, bagging, a random forest and OOB error; [`code/11`](../code/11_boosting.py) writes AdaBoost and gradient boosting by hand.
- Math: [ML_MATH §13](../docs/ML_MATH.md#13-ensembles-bagging-adaboost-gradient-boosting-xgboost).
- **Round 2:** one AdaBoost round ([example 9](../docs/WORKED_EXAMPLES.md#9-adaboost-one-round)), one gradient-boosting round ([example 10](../docs/WORKED_EXAMPLES.md#10-gradient-boosting-one-round-on-squared-loss)), bagged-ensemble variance ([example 12](../docs/WORKED_EXAMPLES.md#12-variance-of-a-bagged-ensemble)); stump vs bagging vs forest vs boosting RMSE and an XGBoost-style random search with early stopping: [`code/18`](../code/18_tree_pruning_and_boosting_details.py). Bagging vs boosting table: [algorithm comparison](../docs/ML_ALGORITHM_COMPARISON.md#bagging-vs-boosting).

## From the reference course: AdaBoost maths and XGBoost similarity

Source: `11.1-+Adaboost+MAth+intuition.pdf`, `13.1-Xgboost+Classifier.pdf`, `13.2-XgboostRegressor.pdf`, `12.2-Out+of+bag+evaluation.pdf`, and the holiday-package and car-price notebooks.

### Bagging vs boosting, as the course draws it

| | Bagging / Random Forest | Boosting |
|---|---|---|
| How learners are built | independently, in parallel, on bootstrap samples | one after another, each fixing the previous errors |
| Base learner | deep trees (low bias, high variance) | stumps or shallow trees (high bias, low variance) |
| What the ensemble fixes | variance | bias |
| Combination | majority vote or average | weighted vote or sum of contributions |

A **weak learner** is a model that does only a little better than chance. A decision stump (a tree of depth 1) is the usual one for AdaBoost.

### AdaBoost, one round with numbers

Start with $n$ rows, each with weight $1/n$. For 8 rows that is $0.125$ each. Suppose the first stump misclassifies 2 of them.

1. **Weighted error:** $\varepsilon = \sum_{i \,\text{wrong}} w_i = 2 \times 0.125 = 0.25$.
2. **Stump weight:** $\alpha = \tfrac{1}{2}\ln\frac{1-\varepsilon}{\varepsilon} = \tfrac{1}{2}\ln 3 = 0.549$. A stump with error 0.5 gets $\alpha = 0$; a perfect stump gets a very large $\alpha$.
3. **Update weights:** multiply wrong rows by $e^{\alpha}$ and correct rows by $e^{-\alpha}$, then divide by the total so the weights sum to 1.
4. Result: each correct row now has weight $0.0833$ and each wrong row $0.2500$. The two wrong rows together hold half of the total weight, so the next stump pays more attention to them.

The final classifier is the sign of $\sum_t \alpha_t h_t(x)$. The course also shows how the next bootstrap-like sample is drawn: the normalised weights become cumulative ranges ("bins") between 0 and 1, and random numbers pick rows, so heavy rows are picked more often. Checked in [`code/21`](../code/21_krish_reference_worked_examples.py), section 4.

### XGBoost classifier: similarity score and gain

The course starts from a base prediction, e.g. $\log(\text{odds}) = 0$ (probability 0.5), and builds trees on the residuals. For classification with log loss, a node's **similarity score** is

$$
\text{Similarity} = \frac{\bigl(\sum_i (y_i - p_i)\bigr)^2}{\sum_i p_i (1 - p_i) + \lambda}
$$

where $y_i - p_i$ is the residual and $p_i(1 - p_i)$ is the weight of each row (the second derivative of log loss). $\lambda$ is the L2 regularisation term.

$$
\text{Gain} = \text{Similarity}_{\text{left}} + \text{Similarity}_{\text{right}} - \text{Similarity}_{\text{root}}
$$

The split with the highest gain is chosen. Leaf output value: $\dfrac{\sum (y_i - p_i)}{\sum p_i(1-p_i) + \lambda}$.

**Worked example.** Eight rows with labels $1, 0, 1, 1, 0, 1, 0, 0$, base probability 0.5, $\lambda = 0$. The residuals are $+0.5$ or $-0.5$ and sum to 0, so the root similarity is 0.

| split | left | right | gain |
|---|---|---|---|
| perfect: left = 4 positives, right = 4 negatives | similarity 4 | similarity 4 | $4 + 4 - 0 = 8$ |
| weaker: left has 3 of 4 positive | lower | lower | 2 |

The leaf output for the all-positive left leaf is $2 / 1 = 2$ in log-odds. Checked in [`code/21`](../code/21_krish_reference_worked_examples.py), section 5.

The prediction combines the base value and every tree, scaled by the learning rate: $\hat{y} = \text{base} + \eta\, T_1(x) + \eta\, T_2(x) + \dots$, passed through the sigmoid for a probability.

For **regression** the same formulas apply with residuals $y_i - \hat{y}_i$ and a denominator that counts rows: $\text{Similarity} = (\sum \text{residual})^2 / (n + \lambda)$.

**Key formulas for boosting.**

- AdaBoost learner weight: $\alpha_m = \tfrac{1}{2}\ln\frac{1-\varepsilon_m}{\varepsilon_m}$, with row weights updated by $w_i \leftarrow w_i\, e^{-\alpha_m y_i h_m(x_i)}$.
- Gradient boosting pseudo-residuals: $r_{im} = -\left.\frac{\partial L(y_i, F(x_i))}{\partial F(x_i)}\right|_{F = F_{m-1}}$, then $F_m = F_{m-1} + \nu\, h_m$.
- For squared loss the pseudo-residual is simply $y_i - F_{m-1}(x_i)$.
- XGBoost leaf weight and split gain (L1 term $\alpha = 0$): $w_j^* = -\frac{G_j}{H_j + \lambda}$ and $\text{Gain} = \tfrac{1}{2}\left[\frac{G_L^2}{H_L+\lambda} + \frac{G_R^2}{H_R+\lambda} - \frac{(G_L+G_R)^2}{H_L+H_R+\lambda}\right] - \gamma$.
- Bagging variance for $B$ models with pairwise correlation $\rho$: $\rho\sigma^2 + \frac{1-\rho}{B}\sigma^2$.

See also: [ML_MATH §13](../docs/ML_MATH.md#13-ensembles-bagging-adaboost-gradient-boosting-xgboost), [worked examples 9 and 10](../docs/WORKED_EXAMPLES.md#9-adaboost-one-round), [diagram of bagging vs boosting](../VISUAL_DIAGRAMS.md#3-decision-tree-split-and-ensembles-bagging-vs-boosting).

### Practical notebook patterns (holiday package, car price)

- Clean inconsistent categories (`"Fe Male"` → `"Female"`, `"Single"` → `"Unmarried"`).
- Impute continuous columns with the median and discrete columns with the mode.
- **Feature extraction:** combine two related columns, e.g. `TotalVisiting = NumberOfPersonVisiting + NumberOfChildrenVisiting`, then drop the originals.
- Split columns into numeric, categorical, discrete (at most 25 unique values) and continuous.
- Preprocess with `ColumnTransformer`: `OneHotEncoder` on categorical columns, `StandardScaler` on numeric ones.
- Tune with `RandomizedSearchCV`, then compare models on accuracy, precision, recall, F1 and ROC-AUC, and plot ROC curves.

## Diagram: random forest sampling and boosting sequence

```mermaid
flowchart TD
    subgraph RF["Random forest: parallel, reduces variance"]
        D0["Training data"] --> BS1["Bootstrap sample + random feature subset"]
        D0 --> BS2["Bootstrap sample + random feature subset"]
        D0 --> BS3["Bootstrap sample + random feature subset"]
        BS1 --> T1["Deep tree 1"]
        BS2 --> T2["Deep tree 2"]
        BS3 --> T3["Deep tree B"]
        T1 --> VOTE["Average or majority vote"]
        T2 --> VOTE
        T3 --> VOTE
    end
    subgraph GB["Boosting: sequential, reduces bias"]
        F0["Initial prediction"] --> E1["Residuals or negative gradients"]
        E1 --> W1["Fit shallow tree 1"]
        W1 --> F1["Add with learning rate"]
        F1 --> E2["New residuals"]
        E2 --> W2["Fit shallow tree 2"]
        W2 --> OUT["Sum of trees"]
    end
```

## Interview questions

1. What is the difference between bagging and boosting? Which reduces variance and which reduces bias?
2. How does AdaBoost reweight samples? Why is it sensitive to label noise?
3. How does gradient boosting work at a high level?
4. When would you choose XGBoost over Random Forest in production?
5. What is early stopping and why is it important for boosting algorithms?
6. Explain the role of learning rate in gradient boosting.
7. How do you interpret feature importance from a tree-based ensemble? What are its limitations?
8. What is out-of-bag evaluation and when is it reliable?
9. Why do tree ensembles not require feature scaling?
10. Describe a situation where you would prefer a simple logistic regression over a gradient boosting model.
11. How would you systematically compare several models on a new tabular dataset?

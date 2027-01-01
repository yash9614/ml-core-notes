# Codebasics ML Interview Q&A — Answered

Sources: the codebasics.io PDFs **"Machine Learning Interview Questions"** (4 pages, question list) and **"Machine Learning Interview Q&A"** (26 pages, questions with answers), from the GenAI BootCamp ML course material. The question list matches [codebasics_questions.md](codebasics_questions.md), which had questions only; this file adds the answers, with trade-offs and gotchas. Answers follow the PDFs and add standard ML detail where the PDF answer is brief. Related notes are linked per question.

**How to use:** answer each question out loud, then compare with the answer. Finish with the [Spot the Bug scenarios](#spot-the-bug--debugging-scenarios).

| Level | Questions |
|---|---|
| [Beginner](#beginner) | B1–B13 |
| [Intermediate](#intermediate) | I1–I11 |
| [Advanced](#advanced) | A1–A10 |
| [Spot the Bug](#spot-the-bug--debugging-scenarios) | S1–S12 |

## Beginner

### B1. What is Machine Learning?

Machine Learning is a branch of AI that builds systems that **learn patterns from data** and improve with experience, instead of following hand-written rules.

- **Traditional programming:** write rules such as "if it has whiskers, four legs and a tail, it is a cat".
- **Machine learning:** give many labelled cat and non-cat images; the model learns the patterns itself.

| Type | What it does | Example |
|---|---|---|
| Supervised | Learns from labelled data | Predicting house prices |
| Unsupervised | Finds hidden patterns in unlabelled data | Customer segmentation |
| Reinforcement | Learns by trial and error through rewards | Teaching a robot to walk |

Applications: spam detection, recommendations, voice assistants, credit risk, disease detection from scans.

See [notes/01-ml-landscape.md](../notes/01-ml-landscape.md).

### B2. Supervised vs unsupervised learning

**Supervised** learning trains on labelled data (inputs with known targets). **Unsupervised** learning works on unlabelled data to find structure such as clusters or lower-dimensional representations.

Gotcha: semi-supervised learning sits between them — a small labelled set plus many unlabelled examples.

### B3. Classification vs regression

| | Classification | Regression |
|---|---|---|
| Target | Discrete categories | Continuous numeric values |
| Goal | Assign labels | Predict a quantity |
| Examples | Spam vs not spam, disease vs no disease | House prices, temperature |
| Algorithms | Logistic regression, SVM, decision trees | Linear regression, SVR, random forest regressor |

Gotcha: logistic regression is a classifier despite its name — it predicts class probabilities.

### B4. What are the ML project steps?

1. **Problem definition and requirements** — business goals, clear ML problem, scope of work.
2. **Data collection** — databases, APIs, files, web scraping.
3. **Data cleaning and pre-processing** — missing values, outliers, inconsistencies, scaling, encoding.
4. **EDA** — distributions, correlations, visualisations.
5. **Feature engineering** — create, select or extract features.
6. **Model selection and training** — choose algorithms, split data or cross-validate, train.
7. **Model evaluation** — accuracy, precision, recall, F1, AUC on validation/test data.
8. **Fine-tuning** — hyperparameter tuning (grid or random search), ensembles.
9. **Deployment** — REST API or cloud, with scalability and low latency.
10. **Monitoring and maintenance** — track real-time performance; detect data drift, concept drift or decay.
11. **Feedback loop** — collect feedback and new data; retrain periodically.

See [notes/codebasics/ml-project-lifecycle.md](../notes/codebasics/ml-project-lifecycle.md).

### B5. Steps in data pre-processing

| Step | Objective | Techniques |
|---|---|---|
| Data cleaning | Remove irrelevant or problematic data | Remove duplicates, fix inconsistent entries (`Male`, `male`, `M`), correct typos, handle outliers with domain knowledge or statistical methods |
| Missing values | Handle incomplete records without bias | Delete rows/columns with too many missing values; impute with mean, median, mode, interpolation, or predictive models (k-NN imputation) |
| Transformation | Convert raw data into a usable format | One-hot or label encoding, log transform (reduce skewness, stabilise variance), binning |
| Normalization | Scale to a fixed range, typically $[0, 1]$ | Useful when scales vary; k-NN, neural networks, gradient-descent models |
| Standardization | Mean 0, standard deviation 1 | SVM, logistic regression, PCA |

Gotchas:

- Fit imputers, encoders and scalers on **training data only**, then apply them to validation/test data, to avoid leakage.
- Mean imputation is sensitive to outliers; median is more robust.
- Min-max normalization is sensitive to outliers; standardization is not bounded to $[0, 1]$.

See [notes/codebasics/feature-engineering.md](../notes/codebasics/feature-engineering.md).

### B6. What is bias?

Bias is the error from approximating a real-world problem, often because the model is **too simple**. High bias leads to **underfitting**: high error on both training and validation data.

### B7. Why is feature scaling important?

Scaling puts features on a similar scale so that large-scale features do not dominate distance calculations or gradients, and gradient descent converges faster.

Trade-off: tree-based models (decision trees, random forests, gradient boosting) split on thresholds per feature and generally do **not** need scaling. Distance-, margin- and gradient-based models do.

### B8. What is regularisation?

A technique to prevent **overfitting** by adding a penalty term to the loss function, discouraging overly complex models.

- **L1 (Lasso):** can shrink some weights to exactly zero — acts as feature selection.
- **L2 (Ridge):** penalises large weights but does not eliminate them.

### B9. L1 vs L2 regularisation

- **L1** adds the sum of **absolute** coefficient values: $\lambda \sum_j |\beta_j|$.
- **L2** adds the sum of **squared** coefficients: $\lambda \sum_j \beta_j^2$.

| | L1 (Lasso) | L2 (Ridge) |
|---|---|---|
| Penalty | Absolute values | Squared values |
| Sparsity | Can set coefficients to zero | Shrinks towards zero, rarely exactly zero |
| Correlated features | Tends to keep one and drop others | Spreads weight across them |

Scale features before regularising, because the penalty depends on coefficient size. See [notes/03-regularization.md](../notes/03-regularization.md).

### B10. Purpose of a confusion matrix

It visualises classification performance by counting:

- **TP** — predicted positive, actually positive
- **TN** — predicted negative, actually negative
- **FP** — predicted positive, actually negative
- **FN** — predicted negative, actually positive

From these you compute accuracy, precision, recall and F1.

### B11. Handling imbalanced data

- **Oversample** the minority class (SMOTE, SMOTE-Tomek links).
- **Undersample** the majority class.
- Use algorithms such as XGBoost with **class weights** (`scale_pos_weight`), or `class_weight='balanced'`.
- Evaluate with precision, recall, F1, PR-AUC and the confusion matrix instead of accuracy.

Gotchas: resample **only the training folds**, never the validation/test data; SMOTE can create unrealistic points in high dimensions or mixed data. See [notes/class-imbalance.md](../notes/class-imbalance.md).

### B12. Purpose of SVM

SVMs are supervised algorithms for classification and regression. In classification, SVM finds the hyperplane that **maximises the margin** between classes; the closest points that define the margin are the **support vectors**. With a soft margin, points inside the margin or on the wrong side are support vectors too.

Gotcha: with overlapping classes, the soft-margin parameter $C$ trades margin width against classification errors. See [notes/07-svm.md](../notes/07-svm.md).

### B13. Purpose of the F1 score

F1 is the **harmonic mean** of precision and recall:

$$F_1 = 2 \cdot \frac{\text{precision} \cdot \text{recall}}{\text{precision} + \text{recall}}$$

It balances precision and recall and is useful when classes are imbalanced. Because it is a harmonic mean, it is low if either precision or recall is low.

## Intermediate

### I1. Data too large to fit in memory

- **Streaming / chunked processing:** read data in chunks (for example `pandas.read_csv(..., chunksize=...)`).
- **Distributed frameworks:** Hadoop or Spark.
- **Compression and smaller dtypes:** compress files; downcast numeric types.

Also: sample when the problem allows; use out-of-core learners such as `SGDClassifier.partial_fit`; store data in columnar formats (Parquet) and read only needed columns.

### I2. Too many features compared to observations

This is related to the **curse of dimensionality** and can cause overfitting, higher complexity and poor generalisation.

- **Feature selection:** for example Lasso (L1) sets irrelevant coefficients to zero.
- **Dimensionality reduction:** **PCA** creates fewer uncorrelated components; **t-SNE** is mainly for visualising high-dimensional data in 2D/3D.

Gotcha: t-SNE is not usually used to create features for a model; it is a visualisation tool, and distances between clusters in a t-SNE plot can be misleading.

### I3. Best fit line in linear regression with gradient descent

The line is $\hat{y} = mx + b$. Minimise the mean squared error:

$$\text{MSE} = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2$$

1. Initialise $m$ and $b$ (random or zero).
2. Compute predictions $\hat{y}$ for all training examples.
3. Compute the MSE loss.
4. Compute gradients (partial derivatives) of the loss with respect to $m$ and $b$:

$$\frac{\partial L}{\partial m} = -\frac{2}{n}\sum_{i=1}^{n} x_i (y_i - \hat{y}_i), \qquad \frac{\partial L}{\partial b} = -\frac{2}{n}\sum_{i=1}^{n} (y_i - \hat{y}_i)$$

5. Update with learning rate $\alpha$:

$$m \leftarrow m - \alpha \frac{\partial L}{\partial m}, \qquad b \leftarrow b - \alpha \frac{\partial L}{\partial b}$$

6. Repeat for many epochs until the loss change is small or a step limit is reached.

```mermaid
flowchart LR
    A[Initialise m, b] --> B[Predict y_hat]
    B --> C[Compute MSE]
    C --> D[Compute gradients]
    D --> E[Update m, b with learning rate]
    E -->|not converged| B
    E -->|converged| F[Best fit line]
```

Gotchas: too large a learning rate can diverge; too small is slow. Scale features for faster convergence. Linear regression also has a closed-form solution (normal equation), which is practical for moderate numbers of features.

### I4. Why is MSE preferred over MAE in linear regression?

The PDF answer: MSE is **differentiable everywhere**, which makes gradient-based optimisation smooth; MAE is **not differentiable at zero**.

Trade-offs to mention:

- MSE penalises large errors more (squared), so it is sensitive to outliers; MAE is more robust.
- MAE is still widely used as an evaluation metric, and subgradient methods handle its kink.

### I5. Encoding nominal vs ordinal categorical variables

| | Nominal | Ordinal |
|---|---|---|
| Order | No inherent order | Meaningful order, not necessarily even spacing |
| Examples | Colour (red, blue, green); city (Mumbai, Delhi, Chennai) | Education (High School < Bachelor < Master < PhD); satisfaction (Poor < Fair < Good < Excellent) |
| Encoding | **One-hot encoding** | **Label encoding** or custom integer mapping |
| Why | Numbers like 1, 2, 3 would imply a false ranking or distance | Order matters, so numeric codes preserve rank |

Gotchas: one-hot encoding creates many columns for high-cardinality features; tree models can sometimes handle ordinal integer codes directly, but linear models would treat label-encoded nominal values as ordered.

### I6. Two independent variables are highly correlated

This is **multicollinearity**. Problems:

- **Unstable coefficients** — small data changes cause large coefficient changes.
- **Reduced interpretability** — hard to separate each variable's effect.
- **Inflated variance** of coefficient estimates.
- **Misleading significance tests** — unreliable p-values.

Detection:

- **Correlation matrix** — strong correlations (for example $> 0.8$).
- **Variance Inflation Factor (VIF)** — VIF $> 5$ or $10$ usually signals a problem.
- **Condition number** — high values (for example $> 30$) may indicate multicollinearity.

Handling:

- Drop one redundant correlated variable.
- Combine related features (ratios, averages) using domain knowledge.
- Use PCA.
- Use **Ridge regression**, which stabilises coefficients.
- Avoid adding correlated features during feature engineering.

Gotcha: multicollinearity mainly hurts **coefficient interpretation**; predictions can still be accurate. See [notes/14-regression-inference-and-diagnostics.md](../notes/14-regression-inference-and-diagnostics.md).

### I7. Bias and variance, underfitting and overfitting

- **Bias:** error from overly simple assumptions. High bias ignores patterns → underfitting. Example: a linear model on non-linear data.
- **Variance:** sensitivity to small fluctuations in training data. High variance captures noise → overfitting. Example: a deep decision tree that fits every point.
- **Trade-off:** reducing bias tends to increase variance, and vice versa; aim for the minimum total error.

| Situation | Training error | Validation error | Interpretation |
|---|---|---|---|
| Underfitting | High | High | High bias |
| Overfitting | Low | High | High variance |

Fixes:

- **High bias:** more complex model, more/better features, non-linear algorithms.
- **High variance:** regularisation (Ridge/Lasso), more data, simpler model.

See [notes/overfitting-underfitting.md](../notes/overfitting-underfitting.md).

### I8. Logistic regression for email click prediction

- **Problem:** target is click (1) or no click (0) — binary classification.
- **Why logistic regression:** outputs probabilities (useful for ranking users) and interpretable coefficients (which factors drive engagement).
- **Sigmoid:** $\sigma(z) = \frac{1}{1 + e^{-z}}$ with $z = w_1 x_1 + \dots + b$ maps any real value to $(0, 1)$; threshold (for example 0.5) to get a class.
- **Features:** user (age, gender, previous purchases), email (subject type, send time, length, offer type), interactions (days since last login, device).
- **Preprocessing:** handle missing values, one-hot encode categoricals, scale numeric features when using regularisation, check VIF.
- **Model:** `LogisticRegression()`, train/test split or cross-validation, L1/L2 regularisation for high-dimensional data.
- **Metrics:** clicks may be rare, so do not rely on accuracy; use precision, recall, F1 and ROC-AUC.
- **Business use:** segment by probability — send to high-likelihood users, avoid low-likelihood users; inspect coefficients.
- **Imbalance:** `class_weight='balanced'`, SMOTE or undersampling.

Gotcha: 0.5 is not always the best threshold; choose it from business costs or a precision–recall curve.

### I9. Fraud detection with 1% fraud and 99% accuracy

**No, 99% accuracy is not necessarily good.** Accuracy is the percentage of correct predictions. If 99% of transactions are legitimate, a model that always predicts "not fraud" is 99% accurate but catches no fraud — **0% recall** on fraud.

| Metric | Why better |
|---|---|
| Precision | How many predicted frauds were actually fraud |
| Recall | How many actual frauds were caught |
| F1 | Harmonic mean of precision and recall |
| ROC-AUC | Performance across thresholds |
| PR-AUC | Often more informative than ROC-AUC for rare positives |
| Confusion matrix | Full picture of TP/FP/TN/FN |

### I10. What is a kernel in SVM?

A kernel is a function that lets SVM separate data that is **not linearly separable** by implicitly mapping it into a higher-dimensional space, where a linear boundary can separate the classes — without explicitly computing the transformed coordinates (the "kernel trick").

| Kernel | When to use |
|---|---|
| Linear | Linearly separable data; many features |
| Polynomial | Curved boundaries with polynomial relationships |
| RBF (Gaussian) | Most popular; complex non-linear data |
| Sigmoid | Similar form to neural network activations; less common |

Gotcha: RBF has hyperparameters $C$ and $\gamma$ to tune; scale features first. See [notes/07-svm.md](../notes/07-svm.md).

### I11. Cancer detection with false negatives

Prioritise **recall**:

$$\text{Recall} = \frac{TP}{TP + FN}$$

A false negative (missed cancer) can have severe consequences; a false positive may cause anxiety or extra tests but is usually less dangerous. Lowering the decision threshold raises recall, usually at the cost of precision.

## Advanced

### A1. MSE as the cost function for logistic regression

Possible, but not ideal:

- **Non-convex loss:** the sigmoid is non-linear, so MSE on top of it gives a non-convex surface with local minima and slow or unstable gradient descent.
- **Weak penalties:** MSE does not penalise confident wrong classifications as strongly as log loss.
- **Wrong distribution assumption:** MSE corresponds to Gaussian errors; binary outcomes follow a Bernoulli distribution.

Use **binary cross-entropy (log loss)**:

$$J(\theta) = -\frac{1}{n} \sum_{i=1}^{n} \left[ y_i \log(\hat{y}_i) + (1 - y_i)\log(1 - \hat{y}_i) \right]$$

It is convex for logistic regression, fits sigmoid outputs, and comes from maximum likelihood.

### A2. Overfitting decision tree; ensembles and feature importance

**Why trees overfit:** they greedily split to reduce impurity and can capture noise; a deep tree can memorise the training set. Risk grows with noisy, sparse or high-dimensional data.

**Limits of depth limits and pruning:** too much restriction can underfit, and a single tree may still miss complex patterns or be unstable.

**How ensembles help:**

- **Random forest (bagging):** trains many trees on bootstrap samples and uses random feature subsets at each split, reducing correlation between trees; averaging or voting reduces **variance**.
- **Gradient boosting (XGBoost, LightGBM):** builds trees sequentially, each correcting previous errors and focusing on hard samples; shrinkage (learning rate) and regularisation control overfitting. Boosting mainly reduces **bias**, though it can overfit if unchecked.

**Feature importance:** a single tree's importance can be unstable and biased towards features with many split points or high cardinality; ensemble importance averaged over many trees is generally more stable and reliable. For correlated features, impurity-based importance can be misleading; permutation importance is an alternative.

See [notes/09-ensembles.md](../notes/09-ensembles.md).

### A3. Standard K-fold on small, imbalanced data

- Few points per fold → high variance between folds.
- With imbalance, some folds may have unrepresentative class proportions, even no minority examples.
- Performance estimates become unstable.
- Problematic when each instance is critical (medical, rare events).

**Stratified K-fold** keeps the original class proportions in each fold, giving a more stable and fair evaluation for imbalanced classification. For very small datasets, repeated stratified K-fold averages over several repeats.

### A4. GridSearchCV is too slow for Random Forest tuning

The space is $4 \times 4 \times 3 \times 4 = 192$ combinations; with $k$-fold CV each combination is trained $k$ times.

**Limitations of grid search:** exhaustive, slow and expensive on large spaces; many combinations are redundant.

**Alternative: `RandomizedSearchCV`** samples a fixed number of combinations (for example 20–30) from the space. It is faster when the space is large and only some parameters matter, and often finds near-optimal results.

**Grid search is still fine** when the space is small, thorough evaluation is required, or compute is not a constraint.

Other options: Bayesian optimisation, or coarse-to-fine search (random search first, then a narrow grid). Trade-off: random search may miss the exact best combination, but usually saves much compute.

### A5. Choosing k for K-means; limitations and evaluation

**Choosing $k$:**

- **Elbow method:** plot inertia (within-cluster sum of squares) against $k$; pick the elbow where gains diminish.
- **Silhouette score:** similarity to own cluster vs other clusters; range $-1$ to $1$, higher is better.

**Limitations:**

| Limitation | Effect |
|---|---|
| Sensitive to initial centroids | May converge to a local minimum |
| Assumes spherical clusters | Poor on complex shapes |
| Sensitive to outliers | Outliers pull centroids |
| Affected by feature scale | Large-scale features dominate distances |

**Fixes:** scale features (`StandardScaler`, `MinMaxScaler`); remove or cap outliers; use **K-means++** initialisation; use DBSCAN for non-spherical clusters or GMM for overlapping clusters.

**Evaluation:** silhouette score, Davies–Bouldin index (lower is better), PCA or t-SNE visualisation, and business validation of the segments.

See [notes/10-clustering.md](../notes/10-clustering.md).

### A6. How DBSCAN overcomes K-means limitations

- **Arbitrary shapes:** density-based grouping finds crescent or nested clusters.
- **No preset $k$:** number of clusters follows from density.
- **Outliers:** labelled as noise instead of pulling centroids.
- **No centroid initialisation:** uses core points and neighbourhood density.

**DBSCAN limitations:** sensitive to $\varepsilon$ and `minPts`; weak in high dimensions; struggles when clusters have **very different densities**.

### A7. Designing an efficient and secure model-serving API

- **Model loading:** load once at startup (global scope or dependency injection), not inside each request handler.
- **Input/output:** define schemas (for example Pydantic in FastAPI); accept JSON and return structured JSON (prediction, probability, model version).
- **Validation:** strict types, ranges, required fields; reject malformed requests with clear error messages.
- **Security:** token-based authentication (API keys, OAuth2); HTTPS.
- **Enhancements:** request and prediction logging, Docker packaging, rate limiting, health checks.

Gotcha: apply the **same preprocessing** used in training (save it with the model) to avoid training–serving skew. See [notes/17-end-to-end-ml-projects.md](../notes/17-end-to-end-ml-projects.md).

### A8. Why Kubernetes for orchestration?

Orchestration automates deployment, scaling, management and networking of containerised applications.

- **Automated scaling:** horizontal pod autoscaling with traffic.
- **Self-healing:** restarts crashed pods.
- **Rolling updates and rollbacks:** zero-downtime updates; quick rollback.
- **Service discovery and load balancing.**
- **Environment consistency:** declarative YAML across dev, test and production.
- **Resource management:** CPU, memory and GPU allocation.
- **Multi-container pods:** model, preprocessing and monitoring side by side.

Trade-off: operational complexity; a single small model service may not need it.

### A9. CI/CD pipeline and Jenkins

CI/CD automates building, testing and deploying code, enabling rapid, reliable delivery.

Jenkins is an open-source automation server that orchestrates pipelines defined in a `Jenkinsfile` and integrates with GitHub, Docker and Kubernetes to:

- test and lint on every commit,
- build Docker images,
- push images to registries,
- deploy to staging or Kubernetes,
- trigger rollbacks or alerts on failures or failed health checks.

For ML, add data validation, model evaluation against a baseline, and model registry steps.

### A10. Data drift and concept drift

| | Data drift | Concept drift |
|---|---|---|
| What changes | Input feature distribution between training and production | Relationship between features and target |
| Effect | Model sees inputs it was not trained on | Same-looking inputs lead to different outcomes |
| Example | Loan applicants after COVID differ from pre-COVID | Fraud patterns evolve over time |

**Impact:** model degradation and wrong predictions, critical in finance, healthcare and other changing domains.

**Detection:**

- Data drift: **PSI** (Population Stability Index) compares production vs training distributions; PSI $\ge 0.2$ suggests significant drift. **CSI** (Characteristic Stability Index) monitors individual features, common in credit risk.
- Concept drift: monitor accuracy, precision or AUC over time; drift detectors such as **DDM** and **ADWIN**.

**Handling:** recalibrate thresholds, retrain on recent data, automate retraining pipelines, or use online learning for gradual adaptation.

See [notes/18-production-ml-and-monitoring.md](../notes/18-production-ml-and-monitoring.md).

## Spot the Bug — debugging scenarios

Based on pitfalls behind the codebasics questions. Find the root cause, then the fix.

**S1. Scaler fitted before the split.**  
*Code:* `X_scaled = StandardScaler().fit_transform(X)` followed by `train_test_split(X_scaled, y)`.  
*Problem:* test data influences scaling statistics — leakage and optimistic scores.  
*Fix:* split first; `fit` on training data only and `transform` the test data, ideally inside a `Pipeline`.

**S2. SMOTE applied before cross-validation.**  
*Code:* `X_res, y_res = SMOTE().fit_resample(X, y)` then `cross_val_score(model, X_res, y_res)`.  
*Problem:* synthetic points from validation folds leak into training folds.  
*Fix:* resample only within each training fold, for example with an imbalanced-learn `Pipeline`.

**S3. Accuracy reported for 1% fraud.**  
*Symptom:* "99% accuracy" for a fraud model that never flags fraud.  
*Problem:* always predicting the majority class gives 99% accuracy.  
*Fix:* report precision, recall, F1, PR-AUC and the confusion matrix; compare against a majority-class baseline.

**S4. Label encoding a nominal feature for linear/logistic regression.**  
*Code:* `df["city"] = LabelEncoder().fit_transform(df["city"])` before logistic regression.  
*Problem:* the model treats city codes as ordered numbers.  
*Fix:* one-hot encode nominal features; keep label/ordinal encoding for ordered categories.

**S5. Gradient descent diverges.**  
*Symptom:* loss becomes `nan` or grows each epoch.  
*Problem:* learning rate too large, or unscaled features.  
*Fix:* reduce the learning rate, standardise features, and plot loss per epoch.

**S6. MSE loss used for logistic regression.**  
*Code:* training a sigmoid model by minimising squared error.  
*Problem:* non-convex loss, local minima, slow learning.  
*Fix:* use binary cross-entropy (`log_loss`).

**S7. Unstratified K-fold on rare classes.**  
*Code:* `KFold(n_splits=5, shuffle=True)` on a dataset with 2% positives.  
*Problem:* some folds may contain very few or no positives, making scores unstable.  
*Fix:* `StratifiedKFold(n_splits=5, shuffle=True, random_state=...)`.

**S8. K-means on unscaled features with outliers.**  
*Symptom:* clusters split mostly by the largest-scale feature; centroids pulled by outliers.  
*Problem:* K-means uses distances and is sensitive to scale and outliers.  
*Fix:* scale features, treat outliers, use K-means++, or try DBSCAN.

**S9. Model loaded inside the prediction endpoint.**  
*Code:* in FastAPI, `model = joblib.load("model.pkl")` inside `@app.post("/predict")`.  
*Problem:* every request reloads the model — slow and memory-heavy.  
*Fix:* load once at startup and reuse it.

**S10. Serving without the training preprocessing.**  
*Symptom:* API predictions differ from notebook predictions for the same rows.  
*Problem:* the API feeds raw inputs to the model without the encoders/scalers fitted during training.  
*Fix:* save and load the full preprocessing + model pipeline.

**S11. Regularised logistic regression without scaling.**  
*Symptom:* coefficients and selected features change when a feature's unit changes.  
*Problem:* the penalty depends on coefficient magnitude, which depends on feature scale.  
*Fix:* standardise numeric features before L1/L2 regularisation.

**S12. Drift unnoticed because only accuracy is monitored without labels.**  
*Symptom:* production quality drops months after deployment.  
*Problem:* ground truth arrives late, and input distributions were not monitored.  
*Fix:* monitor feature distributions with PSI/CSI, watch prediction distributions, and evaluate on delayed labels when available.

---

Back to [interview question list](codebasics_questions.md) · [README](../README.md)

More Spot-the-Bug scenarios (S13–S20): [case-study interview Q&A](case_study_interview_qa.md#spot-the-bug--continued).

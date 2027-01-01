# Industry ML Practice Set

19 small practice items for classical machine learning. Each item is a prompt, followed directly by a reference solution and an explanation. The solutions create their own synthetic data, so no dataset is required. From-scratch implementations are checked against scikit-learn. The remaining items practise pipelines, leakage-safe validation, imbalance, thresholds, calibration, feature importance, business metrics and a model card.

Tested with scikit-learn 1.10.0, NumPy 2.5.5 and pandas 3.1.2.

Related: [from-scratch coding problems](interview_coding_from_scratch.md) · [metrics and validation](notes/12-metrics-and-validation.md) · [calibration and cost-sensitive thresholds](notes/21-calibration-cost-multilabel-classical-vs-dl.md) · [class imbalance](notes/class-imbalance.md) · [ML tracker](https://github.com/yash9614/makan_m/blob/main/ml_tracker.md)

## Contents

- [M1. Fit linear regression with batch gradient descent](#ml-m1)
- [M2. Fit logistic regression with gradient descent](#ml-m2)
- [M3. Choose the best decision tree split by Gini impurity](#ml-m3)
- [M4. Run k-means and compare inertia with sklearn](#ml-m4)
- [M5. Classify with k-nearest neighbours](#ml-m5)
- [M6. Classify with Gaussian naive Bayes](#ml-m6)
- [M7. Build a leakage-safe preprocessing pipeline](#ml-m7)
- [M8. Show how preprocessing before the split leaks information](#ml-m8)
- [M9. Compare class weighting with the default classifier on imbalanced data](#ml-m9)
- [M10. Tune a decision threshold on validation data](#ml-m10)
- [M11. Check probability calibration with the Brier score](#ml-m11)
- [M12. Compare impurity importance with permutation importance](#ml-m12)
- [M13. Choose a threshold using a business profit calculation](#ml-m13)
- [M14. Write a simple model card from evaluation results](#ml-m14)
- [M15. Compare a mean baseline with a regression pipeline](#ml-m15)
- [M16. Use a time-based split instead of a random split](#ml-m16)
- [M17. Keep groups together when splitting repeated entities](#ml-m17)
- [M18. Inspect logistic regression coefficients after scaling](#ml-m18)
- [M19. Detect a feature that leaks the label](#ml-m19)

## From scratch

<a id="ml-m1"></a>

- [ ] **M1** · [Fit linear regression with batch gradient descent](https://github.com/faizanxmulla/CS2007-machine-learning-techniques/blob/main/W2%20-%20Linear%20Regression/4_Optimization.ipynb) · Medium · Gradient descent, standardisation, comparison with least squares

  **Question:** Implement batch gradient descent for multiple linear regression with an intercept, using NumPy only. Standardise the features before training and convert the learned coefficients back to the original scale. Check the coefficients and predictions against sklearn LinearRegression.

  **Solution**

  ```python
  import numpy as np
  from sklearn.linear_model import LinearRegression

  rng = np.random.default_rng(7)
  X = rng.normal(size=(200, 3)) * np.array([1.0, 10.0, 0.1])
  true_w = np.array([2.0, -0.5, 30.0])
  y = 4.0 + X @ true_w + rng.normal(scale=0.5, size=200)

  mu, sigma = X.mean(axis=0), X.std(axis=0)
  Z = (X - mu) / sigma

  w = np.zeros(Z.shape[1])
  b = 0.0
  lr = 0.1
  for _ in range(2000):
      pred = Z @ w + b
      err = pred - y
      w -= lr * (2 / len(y)) * Z.T @ err
      b -= lr * (2 / len(y)) * err.sum()

  w_original = w / sigma
  b_original = b - np.sum(w * mu / sigma)

  sk = LinearRegression().fit(X, y)
  assert np.allclose(w_original, sk.coef_, atol=1e-6)
  assert np.isclose(b_original, sk.intercept_, atol=1e-6)
  print("gradient descent coefficients:", np.round(w_original, 4), "intercept:", round(b_original, 4))
  print("sklearn coefficients:", np.round(sk.coef_, 4), "intercept:", round(sk.intercept_, 4))
  ```

  **Explanation:** The features have very different scales, so one learning rate would be unstable without standardisation. After training, dividing each standardised coefficient by its feature's standard deviation returns it to the original units, and the intercept is adjusted by the same shift. Matching sklearn shows the implementation reached the least-squares solution. In an interview, explain the gradient of mean squared error and why the learning rate and scaling matter.

<a id="ml-m2"></a>

- [ ] **M2** · [Fit logistic regression with gradient descent](https://github.com/faizanxmulla/CS2007-machine-learning-techniques/blob/main/W5%20-%20Logistic%20Regression/1LoR.ipynb) · Medium · Sigmoid, log loss, gradient descent

  **Question:** Implement binary logistic regression with batch gradient descent and no regularisation. Use a numerically stable sigmoid. Compare predicted probabilities and accuracy with sklearn LogisticRegression using no penalty, or a very large C if the installed version removed penalty.

  **Solution**

  ```python
  import numpy as np
  from sklearn.linear_model import LogisticRegression

  rng = np.random.default_rng(11)
  X = rng.normal(size=(400, 2))
  logits = -0.3 + 1.5 * X[:, 0] - 2.0 * X[:, 1]
  p = 1 / (1 + np.exp(-logits))
  y = (rng.random(400) < p).astype(float)

  def sigmoid(z):
      z = np.clip(z, -30, 30)
      return 1 / (1 + np.exp(-z))

  Xb = np.column_stack([np.ones(len(X)), X])
  w = np.zeros(Xb.shape[1])
  for _ in range(5000):
      grad = Xb.T @ (sigmoid(Xb @ w) - y) / len(y)
      w -= 0.5 * grad

  prob = sigmoid(Xb @ w)
  sk = LogisticRegression(C=1e6, max_iter=5000).fit(X, y)
  sk_prob = sk.predict_proba(X)[:, 1]
  assert np.max(np.abs(prob - sk_prob)) < 0.01
  assert np.mean((prob >= 0.5) == (sk_prob >= 0.5)) == 1
  print("scratch weights [intercept, x1, x2]:", np.round(w, 3))
  print("sklearn weights:", np.round(np.r_[sk.intercept_, sk.coef_[0]], 3))
  print("max probability difference:", round(float(np.max(np.abs(prob - sk_prob))), 5))
  ```

  **Explanation:** The gradient of log loss has the same form as linear regression, but the prediction is passed through the sigmoid. Clipping the linear score avoids overflow in the exponential. sklearn applies L2 regularisation by default, so a very large C makes the comparison close to unregularised training. Small remaining differences come from the optimiser stopping before the exact optimum.

<a id="ml-m3"></a>

- [ ] **M3** · [Choose the best decision tree split by Gini impurity](https://github.com/faizanxmulla/CS2007-machine-learning-techniques/blob/main/W9%20-%20Decision%20Trees/DT.ipynb) · Medium · Gini impurity, candidate thresholds, decision stump

  **Question:** For a binary target, evaluate every midpoint between consecutive sorted values of each feature as a split. Choose the split with the lowest weighted Gini impurity. Compare the chosen feature, threshold and impurity decrease with a depth-1 DecisionTreeClassifier.

  **Solution**

  ```python
  import numpy as np
  from sklearn.tree import DecisionTreeClassifier

  X = np.array([
      [1.0, 2.0], [2.0, 5.0], [3.0, 1.0], [4.0, 4.0],
      [5.0, 3.0], [6.0, 6.0], [7.0, 2.0], [8.0, 5.0],
  ])
  y = np.array([0, 0, 0, 1, 1, 1, 1, 1])

  def gini(labels):
      if len(labels) == 0:
          return 0.0
      p = np.mean(labels == 1)
      return 1 - p**2 - (1 - p)**2

  parent = gini(y)
  best = None
  for feature in range(X.shape[1]):
      values = np.unique(X[:, feature])
      for left, right in zip(values[:-1], values[1:]):
          threshold = (left + right) / 2
          mask = X[:, feature] <= threshold
          weighted = mask.mean() * gini(y[mask]) + (~mask).mean() * gini(y[~mask])
          gain = parent - weighted
          if best is None or gain > best["gain"]:
              best = {"feature": feature, "threshold": threshold, "gain": gain, "weighted": weighted}

  tree = DecisionTreeClassifier(max_depth=1, random_state=0).fit(X, y)
  sk_feature = int(tree.tree_.feature[0])
  sk_threshold = float(tree.tree_.threshold[0])
  assert best["feature"] == sk_feature
  assert np.isclose(best["threshold"], sk_threshold)
  print(best)
  print("sklearn feature:", sk_feature, "threshold:", sk_threshold)
  ```

  **Explanation:** Gini impurity is 0 when a node contains one class and is highest, for a binary target, when classes are balanced. The weighted child impurity is compared with the parent impurity. A depth-1 tree is a stump, so its root split is exactly this search. Ties can be broken differently by sklearn, so check the impurity as well as the chosen threshold when results differ.

<a id="ml-m4"></a>

- [ ] **M4** · [Run k-means and compare inertia with sklearn](https://github.com/faizanxmulla/CS2007-machine-learning-techniques/blob/main/W11%20-%20KMeans/KMeans.ipynb) · Medium · K-means, assignment, centroid update, inertia

  **Question:** Implement k-means with a fixed initialisation: use three given starting centres. Repeat assignment and update until the labels stop changing. Compare the final inertia and cluster sizes with sklearn KMeans initialised with the same centres and n_init=1.

  **Solution**

  ```python
  import numpy as np
  from sklearn.cluster import KMeans

  rng = np.random.default_rng(3)
  X = np.vstack([
      rng.normal(loc=[0, 0], scale=0.4, size=(40, 2)),
      rng.normal(loc=[4, 4], scale=0.4, size=(40, 2)),
      rng.normal(loc=[0, 5], scale=0.4, size=(40, 2)),
  ])
  centres = X[[0, 45, 90]].copy()

  def assign(X, centres):
      distances = ((X[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
      return distances.argmin(axis=1)

  labels = None
  for _ in range(100):
      new_labels = assign(X, centres)
      if labels is not None and np.array_equal(new_labels, labels):
          break
      labels = new_labels
      for k in range(len(centres)):
          centres[k] = X[labels == k].mean(axis=0)

  inertia = sum(((X[labels == k] - centres[k]) ** 2).sum() for k in range(len(centres)))
  sk = KMeans(n_clusters=3, init=X[[0, 45, 90]], n_init=1, random_state=0).fit(X)
  assert np.isclose(inertia, sk.inertia_, rtol=1e-6)
  assert sorted(np.bincount(labels)) == sorted(np.bincount(sk.labels_))
  print("scratch inertia:", round(float(inertia), 4), "sklearn inertia:", round(float(sk.inertia_), 4))
  print("cluster sizes:", np.bincount(labels).tolist())
  ```

  **Explanation:** Each iteration assigns every point to the nearest centre and then moves each centre to the mean of its points. Inertia is the sum of squared distances to the assigned centre. Different starting centres can find different local minima, so the comparison fixes the initial centres. sklearn also uses smarter initialisation by default, which is why n_init and init are set explicitly.

<a id="ml-m5"></a>

- [ ] **M5** · [Classify with k-nearest neighbours](https://github.com/faizanxmulla/CS2007-machine-learning-techniques/blob/main/W7%20-%20KNN/KNN.ipynb) · Easy · Euclidean distance, majority vote, scaling

  **Question:** Implement a k-nearest neighbours classifier for binary labels using Euclidean distance and a majority vote. Use an odd k to avoid ties. Compare predictions with sklearn KNeighborsClassifier on the same training and test rows.

  **Solution**

  ```python
  import numpy as np
  from sklearn.neighbors import KNeighborsClassifier
  from sklearn.preprocessing import StandardScaler

  rng = np.random.default_rng(5)
  X = rng.normal(size=(120, 2)) * np.array([1.0, 8.0])
  y = (X[:, 0] + 0.15 * X[:, 1] + rng.normal(scale=0.4, size=120) > 0).astype(int)
  X_train, X_test = X[:90], X[90:]
  y_train, y_test = y[:90], y[90:]

  scaler = StandardScaler().fit(X_train)
  Z_train = scaler.transform(X_train)
  Z_test = scaler.transform(X_test)

  def knn_predict(Z_train, y_train, Z_test, k=5):
      preds = []
      for row in Z_test:
          dist = np.sqrt(((Z_train - row) ** 2).sum(axis=1))
          nearest = np.argsort(dist)[:k]
          preds.append(int(np.mean(y_train[nearest]) >= 0.5))
      return np.array(preds)

  pred = knn_predict(Z_train, y_train, Z_test, k=5)
  sk = KNeighborsClassifier(n_neighbors=5).fit(Z_train, y_train)
  assert np.array_equal(pred, sk.predict(Z_test))
  print("test accuracy:", round(float(np.mean(pred == y_test)), 3))
  print("predictions match sklearn:", bool(np.array_equal(pred, sk.predict(Z_test))))
  ```

  **Explanation:** kNN stores the training data and predicts from nearby labelled rows. Distance is dominated by the feature with the larger scale, so scaling is fitted on the training rows only. An odd k avoids a two-class tie. If distances tie at the boundary of the neighbour set, implementations can choose different neighbours, so include a tie check if predictions differ.

<a id="ml-m6"></a>

- [ ] **M6** · [Classify with Gaussian naive Bayes](https://github.com/faizanxmulla/CS2007-machine-learning-techniques/blob/main/W6%20-%20Naive%20Bayes/3GaussianNB.ipynb) · Medium · Class priors, Gaussian likelihood, log probabilities

  **Question:** Implement Gaussian naive Bayes for a binary target. Estimate each class prior and, for each feature, the class mean and variance. Use log probabilities to avoid underflow. Compare predicted classes with sklearn GaussianNB.

  **Solution**

  ```python
  import numpy as np
  from sklearn.naive_bayes import GaussianNB

  rng = np.random.default_rng(9)
  X0 = rng.normal(loc=[0.0, 1.0], scale=[1.0, 1.5], size=(80, 2))
  X1 = rng.normal(loc=[2.0, 2.5], scale=[1.2, 1.0], size=(70, 2))
  X = np.vstack([X0, X1])
  y = np.array([0] * 80 + [1] * 70)

  classes = np.array([0, 1])
  priors, means, variances = {}, {}, {}
  for c in classes:
      Xc = X[y == c]
      priors[c] = len(Xc) / len(X)
      means[c] = Xc.mean(axis=0)
      variances[c] = Xc.var(axis=0)

  def predict(rows):
      out = []
      for row in rows:
          scores = []
          for c in classes:
              log_likelihood = -0.5 * np.sum(np.log(2 * np.pi * variances[c]) + (row - means[c]) ** 2 / variances[c])
              scores.append(np.log(priors[c]) + log_likelihood)
          out.append(classes[int(np.argmax(scores))])
      return np.array(out)

  pred = predict(X)
  sk = GaussianNB().fit(X, y)
  assert np.array_equal(pred, sk.predict(X))
  print("accuracy:", round(float(np.mean(pred == y)), 3))
  print("matches sklearn:", bool(np.array_equal(pred, sk.predict(X))))
  ```

  **Explanation:** Naive Bayes multiplies the class prior by the feature likelihoods and assumes features are independent given the class. Gaussian naive Bayes models each feature within a class as a normal distribution. Adding log probabilities is equivalent to multiplying probabilities and is safer numerically. sklearn adds a small variance smoothing term, which rarely changes predictions on well-behaved data but can matter when a feature is constant within a class.

## Pipelines

<a id="ml-m7"></a>

- [ ] **M7** · [Build a leakage-safe preprocessing pipeline](https://github.com/faizanxmulla/CS2008-machine-learning-practice/blob/main/W2%20-%20Data%20Preprocessing/6Pipeline.ipynb) · Medium · Pipeline, ColumnTransformer, imputation, one-hot encoding

  **Question:** Create a mixed table with numeric and categorical columns and some missing values. Build a ColumnTransformer that imputes and scales numeric columns and imputes and one-hot encodes categorical columns, then fit logistic regression in a Pipeline. Evaluate with stratified cross-validation. Confirm that preprocessing is fitted inside each fold.

  **Solution**

  ```python
  import numpy as np
  import pandas as pd
  from sklearn.compose import ColumnTransformer
  from sklearn.impute import SimpleImputer
  from sklearn.linear_model import LogisticRegression
  from sklearn.model_selection import StratifiedKFold, cross_val_score
  from sklearn.pipeline import Pipeline
  from sklearn.preprocessing import OneHotEncoder, StandardScaler

  rng = np.random.default_rng(4)
  n = 300
  df = pd.DataFrame({
      "tenure": rng.normal(12, 5, n),
      "spend": rng.normal(100, 30, n),
      "region": rng.choice(["North", "South", "East"], n),
      "plan": rng.choice(["basic", "pro"], n),
  })
  df.loc[rng.choice(n, 20, replace=False), "spend"] = np.nan
  df.loc[rng.choice(n, 15, replace=False), "region"] = None
  logit = -1 + 0.08 * df["tenure"] + 0.01 * df["spend"].fillna(100) + (df["plan"] == "pro") * 0.8
  y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

  numeric = ["tenure", "spend"]
  categorical = ["region", "plan"]
  preprocess = ColumnTransformer([
      ("num", Pipeline([
          ("impute", SimpleImputer(strategy="median")),
          ("scale", StandardScaler()),
      ]), numeric),
      ("cat", Pipeline([
          ("impute", SimpleImputer(strategy="most_frequent")),
          ("onehot", OneHotEncoder(handle_unknown="ignore")),
      ]), categorical),
  ])
  model = Pipeline([
      ("preprocess", preprocess),
      ("clf", LogisticRegression(max_iter=1000)),
  ])
  cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
  scores = cross_val_score(model, df, y, cv=cv, scoring="roc_auc")
  assert len(scores) == 5
  assert scores.mean() > 0.6
  print("fold ROC AUC:", np.round(scores, 3))
  print("mean ROC AUC:", round(float(scores.mean()), 3))
  ```

  **Explanation:** Putting imputation, scaling and encoding inside the pipeline means each cross-validation fold fits those steps on its own training rows. Fitting them on the full dataset before splitting leaks information from the validation rows. handle_unknown='ignore' lets the model score a category that was absent from training.

<a id="ml-m8"></a>

- [ ] **M8** · [Show how preprocessing before the split leaks information](https://github.com/faizanxmulla/CS2007-machine-learning-techniques/blob/main/Additional%20topics/How%20To%20Split%20The%20Data%20Effectively.ipynb) · Hard · Data leakage, cross-validation, target leakage

  **Question:** Construct a dataset where a feature is pure noise, but a preprocessing step uses the target. Compare cross-validated ROC AUC when target encoding is fitted before the split with the AUC when the same encoding is fitted inside a pipeline on training folds only. The leaked version should look much better than the safe version.

  **Solution**

  ```python
  import numpy as np
  import pandas as pd
  from sklearn.linear_model import LogisticRegression
  from sklearn.model_selection import StratifiedKFold, cross_val_score
  from sklearn.pipeline import Pipeline
  from sklearn.preprocessing import FunctionTransformer

  rng = np.random.default_rng(21)
  n = 240
  df = pd.DataFrame({"group": [f"g{i}" for i in range(n)]})
  y = rng.integers(0, 2, n)

  # Leak: the encoding is computed once from every row, including rows that later become validation rows.
  full_rates = pd.Series(y, index=df.index).groupby(df["group"]).transform("mean")
  leaked_X = full_rates.to_numpy().reshape(-1, 1)
  cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
  leaked_scores = cross_val_score(LogisticRegression(), leaked_X, y, cv=cv, scoring="roc_auc")

  class SafeTargetEncoder:
      def fit(self, X, y):
          self.rates_ = pd.Series(y, index=X.index).groupby(X["group"]).mean()
          self.default_ = float(np.mean(y))
          return self
      def transform(self, X):
          return X["group"].map(self.rates_).fillna(self.default_).to_numpy().reshape(-1, 1)
      def fit_transform(self, X, y):
          return self.fit(X, y).transform(X)
      def get_params(self, deep=True):
          return {}
      def set_params(self, **params):
          return self

  safe = Pipeline([
      ("encode", SafeTargetEncoder()),
      ("clf", LogisticRegression()),
  ])
  safe_scores = cross_val_score(safe, df, y, cv=cv, scoring="roc_auc")
  assert leaked_scores.mean() > 0.95
  assert safe_scores.mean() < 0.7
  print("leaked mean AUC:", round(float(leaked_scores.mean()), 3))
  print("safe mean AUC:", round(float(safe_scores.mean()), 3))
  ```

  **Explanation:** Each group appears once, so encoding a group with its own target reproduces the label. If that encoding is computed before cross-validation, every validation row carries its own answer. Fitting the encoder only on the training fold leaves unseen groups at the training default, and the noise feature has no real signal. The safe encoder here is deliberately simple; production target encoding also needs smoothing and out-of-fold estimates.

<a id="ml-m15"></a>

- [ ] **M15** · [Compare a mean baseline with a regression pipeline](https://github.com/faizanxmulla/CS2008-machine-learning-practice/blob/main/W1%20-%20Introduction/endtoend_ML.ipynb) · Easy · Baseline, MAE, RMSE, pipeline

  **Question:** Build a regression dataset, split it into train and test sets, and compare a baseline that always predicts the training mean with a linear regression pipeline that imputes and scales numeric features. Report MAE and RMSE. The model should beat the baseline on the test set.

  **Solution**

  ```python
  import numpy as np
  import pandas as pd
  from sklearn.dummy import DummyRegressor
  from sklearn.impute import SimpleImputer
  from sklearn.linear_model import LinearRegression
  from sklearn.metrics import mean_absolute_error, mean_squared_error
  from sklearn.model_selection import train_test_split
  from sklearn.pipeline import Pipeline
  from sklearn.preprocessing import StandardScaler

  rng = np.random.default_rng(1)
  n = 500
  df = pd.DataFrame({
      "size": rng.normal(50, 10, n),
      "age": rng.normal(8, 3, n),
  })
  df.loc[rng.choice(n, 25, replace=False), "age"] = np.nan
  y = 20 + 1.8 * df["size"] - 2.5 * df["age"].fillna(8) + rng.normal(scale=4, size=n)
  X_train, X_test, y_train, y_test = train_test_split(df, y, test_size=0.25, random_state=0)

  baseline = DummyRegressor(strategy="mean").fit(X_train, y_train)
  model = Pipeline([
      ("impute", SimpleImputer(strategy="median")),
      ("scale", StandardScaler()),
      ("reg", LinearRegression()),
  ]).fit(X_train, y_train)

  def report(name, pred):
      return {
          "model": name,
          "mae": round(mean_absolute_error(y_test, pred), 3),
          "rmse": round(mean_squared_error(y_test, pred) ** 0.5, 3),
      }

  rows = [report("mean baseline", baseline.predict(X_test)), report("linear pipeline", model.predict(X_test))]
  assert rows[1]["mae"] < rows[0]["mae"]
  print(pd.DataFrame(rows).to_string(index=False))
  ```

  **Explanation:** A baseline shows whether the model adds value. The mean predictor is the right baseline for MAE or RMSE comparisons when no simpler business rule exists. Keeping imputation inside the pipeline prevents the test set from influencing the imputed values. Report errors in the target's units so stakeholders can judge whether the improvement matters.

## Imbalance and thresholds

<a id="ml-m9"></a>

- [ ] **M9** · [Compare class weighting with the default classifier on imbalanced data](https://github.com/faizanxmulla/CS2008-machine-learning-practice/blob/main/W2%20-%20Data%20Preprocessing/5HandlingImbalancedData.ipynb) · Medium · Class imbalance, class_weight, precision-recall AUC

  **Question:** Create a binary dataset with about 8% positive cases. Train logistic regression with and without balanced class weights. Compare ROC AUC, average precision, recall and precision at a 0.5 threshold. Explain why accuracy is a poor headline metric here.

  **Solution**

  ```python
  import numpy as np
  from sklearn.linear_model import LogisticRegression
  from sklearn.metrics import accuracy_score, average_precision_score, precision_score, recall_score, roc_auc_score
  from sklearn.model_selection import train_test_split

  rng = np.random.default_rng(8)
  n = 2000
  X = rng.normal(size=(n, 4))
  logits = -3.0 + 1.2 * X[:, 0] - 0.8 * X[:, 1] + 0.5 * X[:, 2]
  y = (rng.random(n) < 1 / (1 + np.exp(-logits))).astype(int)
  X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)

  rows = []
  for name, weight in [("default", None), ("balanced", "balanced")]:
      model = LogisticRegression(class_weight=weight, max_iter=1000).fit(X_train, y_train)
      prob = model.predict_proba(X_test)[:, 1]
      pred = (prob >= 0.5).astype(int)
      rows.append({
          "model": name,
          "accuracy": round(accuracy_score(y_test, pred), 3),
          "roc_auc": round(roc_auc_score(y_test, prob), 3),
          "avg_precision": round(average_precision_score(y_test, prob), 3),
          "precision": round(precision_score(y_test, pred, zero_division=0), 3),
          "recall": round(recall_score(y_test, pred, zero_division=0), 3),
      })

  import pandas as pd
  result = pd.DataFrame(rows).set_index("model")
  baseline_accuracy = round(float(1 - y_test.mean()), 3)
  assert result.loc["balanced", "recall"] > result.loc["default", "recall"]
  print("positive rate:", round(float(y.mean()), 3), "always-negative accuracy:", baseline_accuracy)
  print(result)
  ```

  **Explanation:** A model that predicts the majority class can have high accuracy while finding none of the rare positives. Balanced class weights increase the penalty for missing the minority class, which usually raises recall and lowers precision at the same 0.5 threshold. Average precision is more informative than ROC AUC when positives are rare. Report the positive rate alongside accuracy.

<a id="ml-m10"></a>

- [ ] **M10** · [Tune a decision threshold on validation data](https://github.com/faizanxmulla/CS2008-machine-learning-practice/blob/main/W1%20-%20Introduction/endtoend_ML.ipynb) · Hard · Threshold tuning, validation set, test set, F1

  **Question:** Split data into training, validation and test sets. Fit logistic regression on the training set. Choose the probability threshold that maximises F1 on the validation set, then report precision, recall and F1 on the test set at 0.5 and at the chosen threshold. Do not choose the threshold on the test set.

  **Solution**

  ```python
  import numpy as np
  from sklearn.linear_model import LogisticRegression
  from sklearn.metrics import f1_score, precision_score, recall_score
  from sklearn.model_selection import train_test_split

  rng = np.random.default_rng(12)
  n = 1500
  X = rng.normal(size=(n, 3))
  logits = -1.2 + 1.4 * X[:, 0] - 0.7 * X[:, 1]
  y = (rng.random(n) < 1 / (1 + np.exp(-logits))).astype(int)

  X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=1)
  X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=1)

  model = LogisticRegression(max_iter=1000).fit(X_train, y_train)
  val_prob = model.predict_proba(X_val)[:, 1]
  thresholds = np.linspace(0.1, 0.9, 33)
  f1s = [f1_score(y_val, (val_prob >= t).astype(int)) for t in thresholds]
  best_threshold = float(thresholds[int(np.argmax(f1s))])

  test_prob = model.predict_proba(X_test)[:, 1]
  def scores(threshold):
      pred = (test_prob >= threshold).astype(int)
      return {
          "precision": round(precision_score(y_test, pred, zero_division=0), 3),
          "recall": round(recall_score(y_test, pred, zero_division=0), 3),
          "f1": round(f1_score(y_test, pred, zero_division=0), 3),
      }

  default_scores = scores(0.5)
  tuned_scores = scores(best_threshold)
  assert 0.1 <= best_threshold <= 0.9
  print("chosen threshold:", round(best_threshold, 3))
  print("test at 0.5:", default_scores)
  print("test at chosen threshold:", tuned_scores)
  ```

  **Explanation:** The threshold is a decision rule, not part of model fitting. Choosing it on the test set makes the reported test score optimistic. Validation data is used for the choice, and the test set is used once for the final comparison. F1 is only one possible objective; a business cost can justify a different threshold.

<a id="ml-m11"></a>

- [ ] **M11** · [Check probability calibration with the Brier score](https://github.com/faizanxmulla/CS2007-machine-learning-techniques/blob/main/W5%20-%20Logistic%20Regression/1LoR.ipynb) · Medium · Calibration, Brier score, reliability table

  **Question:** Fit logistic regression and a random forest on the same classification data. Compare Brier scores, where lower is better. Build a reliability table that groups predicted probabilities into bins and compares the mean predicted probability with the observed positive rate.

  **Solution**

  ```python
  import numpy as np
  import pandas as pd
  from sklearn.ensemble import RandomForestClassifier
  from sklearn.linear_model import LogisticRegression
  from sklearn.metrics import brier_score_loss
  from sklearn.model_selection import train_test_split

  rng = np.random.default_rng(15)
  n = 1800
  X = rng.normal(size=(n, 4))
  logits = -0.2 + 1.1 * X[:, 0] - 0.9 * X[:, 1] + 0.4 * X[:, 2]
  y = (rng.random(n) < 1 / (1 + np.exp(-logits))).astype(int)
  X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=2)

  models = {
      "logistic": LogisticRegression(max_iter=1000),
      "forest": RandomForestClassifier(n_estimators=200, random_state=2),
  }
  probs = {}
  for name, model in models.items():
      model.fit(X_train, y_train)
      probs[name] = model.predict_proba(X_test)[:, 1]
      print(name, "Brier:", round(brier_score_loss(y_test, probs[name]), 4))

  bins = pd.cut(probs["logistic"], bins=np.linspace(0, 1, 6), include_lowest=True)
  table = pd.DataFrame({"prob": probs["logistic"], "y": y_test, "bin": bins}).groupby("bin", observed=True).agg(
      rows=("y", "size"),
      mean_predicted=("prob", "mean"),
      observed_rate=("y", "mean"),
  ).round(3)
  assert brier_score_loss(y_test, probs["logistic"]) < 0.25
  print(table)
  ```

  **Explanation:** A well-calibrated model that predicts 0.7 should be positive about 70% of the time. The Brier score is the mean squared error of predicted probabilities, so it rewards both discrimination and calibration. A reliability table shows where probabilities are too high or too low. Tree ensembles can be less well calibrated than logistic regression, which is why calibration is checked separately from accuracy.

## Interpretation

<a id="ml-m12"></a>

- [ ] **M12** · [Compare impurity importance with permutation importance](https://github.com/faizanxmulla/CS2008-machine-learning-practice/blob/main/W10%20-%20Ensemble-RandomForests/2Bagging%20%26%20RF%20on%20california.ipynb) · Medium · Feature importance, permutation importance, correlated features

  **Question:** Train a random forest on data where two features are strongly correlated and one feature is noise. Compare the model's impurity-based feature importances with permutation importance on a held-out test set. Explain why the two rankings can differ.

  **Solution**

  ```python
  import numpy as np
  import pandas as pd
  from sklearn.ensemble import RandomForestRegressor
  from sklearn.inspection import permutation_importance
  from sklearn.model_selection import train_test_split

  rng = np.random.default_rng(6)
  n = 800
  x1 = rng.normal(size=n)
  x2 = x1 + rng.normal(scale=0.05, size=n)
  noise = rng.normal(size=n)
  useful = rng.normal(size=n)
  y = 3 * x1 + 1.5 * useful + rng.normal(scale=0.3, size=n)
  X = pd.DataFrame({"x1": x1, "x2_copy": x2, "useful": useful, "noise": noise})
  X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)

  model = RandomForestRegressor(n_estimators=200, random_state=0).fit(X_train, y_train)
  impurity = pd.Series(model.feature_importances_, index=X.columns, name="impurity")
  perm = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=0)
  permutation = pd.Series(perm.importances_mean, index=X.columns, name="permutation")
  result = pd.concat([impurity, permutation], axis=1).sort_values("permutation", ascending=False).round(3)
  assert result.loc["noise", "permutation"] < result.loc["useful", "permutation"]
  print(result)
  ```

  **Explanation:** Impurity importance is computed from the training data and can favour continuous or high-cardinality features. It can also split credit between correlated features. Permutation importance measures the drop in held-out score when one feature is shuffled. If two features carry the same information, shuffling one may barely hurt because the other remains, so both can look unimportant. Use held-out data and repeat the permutation.

<a id="ml-m18"></a>

- [ ] **M18** · [Inspect logistic regression coefficients after scaling](https://github.com/faizanxmulla/CS2007-machine-learning-techniques/blob/main/W5%20-%20Logistic%20Regression/1LoR.ipynb) · Easy · Coefficients, odds ratios, scaling

  **Question:** Fit logistic regression on standardised features and convert coefficients to odds ratios. Report the direction of each coefficient and check that the strongest absolute coefficient matches the feature with the largest true effect.

  **Solution**

  ```python
  import numpy as np
  import pandas as pd
  from sklearn.linear_model import LogisticRegression
  from sklearn.pipeline import Pipeline
  from sklearn.preprocessing import StandardScaler

  rng = np.random.default_rng(10)
  n = 1000
  X = pd.DataFrame({
      "price": rng.normal(size=n),
      "visits": rng.normal(size=n),
      "complaints": rng.normal(size=n),
  })
  logits = -0.2 - 1.6 * X["price"] + 0.7 * X["visits"] + 0.2 * X["complaints"]
  y = (rng.random(n) < 1 / (1 + np.exp(-logits))).astype(int)

  model = Pipeline([
      ("scale", StandardScaler()),
      ("clf", LogisticRegression(max_iter=1000)),
  ]).fit(X, y)
  coef = model.named_steps["clf"].coef_[0]
  result = pd.DataFrame({
      "feature": X.columns,
      "coefficient": coef.round(3),
      "odds_ratio": np.exp(coef).round(3),
  }).sort_values("coefficient", key=np.abs, ascending=False)
  assert result.iloc[0]["feature"] == "price"
  assert result.loc[result["feature"].eq("price"), "coefficient"].iloc[0] < 0
  print(result.to_string(index=False))
  ```

  **Explanation:** After standardisation, coefficients are comparable in units of one standard deviation. A negative coefficient lowers the predicted log-odds. The odds ratio is exp(coefficient): below 1 means lower odds, above 1 means higher odds. Coefficients describe association in the fitted model, not a causal effect.

## Business evaluation

<a id="ml-m13"></a>

- [ ] **M13** · [Choose a threshold using a business profit calculation](https://github.com/faizanxmulla/CS2008-machine-learning-practice/blob/main/W1%20-%20Introduction/endtoend_ML.ipynb) · Hard · Cost-sensitive threshold, expected profit, confusion matrix

  **Question:** A retention offer costs 8 per contacted customer. A contacted customer who would have churned is saved with probability 0.4, and a saved customer is worth 100. Contacting a customer who would not have churned still costs 8 and saves nothing. Using predicted churn probabilities, evaluate profit on a test set across thresholds and choose the threshold with the highest profit. Compare it with 0.5.

  **Solution**

  ```python
  import numpy as np
  import pandas as pd
  from sklearn.linear_model import LogisticRegression
  from sklearn.model_selection import train_test_split

  rng = np.random.default_rng(18)
  n = 2500
  X = rng.normal(size=(n, 3))
  logits = -0.8 + 1.3 * X[:, 0] - 0.6 * X[:, 1] + 0.4 * X[:, 2]
  y = (rng.random(n) < 1 / (1 + np.exp(-logits))).astype(int)
  X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=3)
  model = LogisticRegression(max_iter=1000).fit(X_train, y_train)
  prob = model.predict_proba(X_test)[:, 1]

  offer_cost = 8
  save_probability = 0.4
  saved_value = 100

  def profit(threshold):
      contact = prob >= threshold
      saved = contact & (y_test == 1)
      return float(saved.sum() * save_probability * saved_value - contact.sum() * offer_cost)

  rows = []
  for threshold in np.linspace(0.05, 0.95, 19):
      rows.append({"threshold": round(float(threshold), 2), "profit": round(profit(threshold), 1),
                   "contacted": int((prob >= threshold).sum())})
  result = pd.DataFrame(rows)
  best = result.loc[result["profit"].idxmax()]
  profit_05 = profit(0.5)
  assert best["profit"] >= profit_05
  print(result.to_string(index=False))
  print("best threshold:", best["threshold"], "profit:", best["profit"], "profit at 0.5:", round(profit_05, 1))
  ```

  **Explanation:** The profit calculation values true positives by the expected saved value and subtracts the offer cost for every contacted customer, including false positives. The threshold that maximises F1 is not necessarily the threshold that maximises profit. The save probability is an assumption and should come from an experiment or a documented estimate. Evaluate the chosen threshold on data that was not used to choose it when reporting a final result.

<a id="ml-m14"></a>

- [ ] **M14** · [Write a simple model card from evaluation results](https://github.com/faizanxmulla/deep-learning-portfolio/blob/main/Kaggle%20Datasets/Breast%20Cancer%20Prediction/breast_ann.ipynb) · Easy · Model card, intended use, metrics, limitations

  **Question:** Train a small classifier and write a model card as a dictionary with intended use, data, metrics, threshold, limitations and a monitoring note. Check that the required fields are present and that the reported ROC AUC matches the evaluated model.

  **Solution**

  ```python
  import numpy as np
  from sklearn.linear_model import LogisticRegression
  from sklearn.metrics import roc_auc_score
  from sklearn.model_selection import train_test_split

  rng = np.random.default_rng(2)
  n = 600
  X = rng.normal(size=(n, 3))
  y = (rng.random(n) < 1 / (1 + np.exp(-(-0.4 + X[:, 0] - 0.5 * X[:, 1])))).astype(int)
  X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
  model = LogisticRegression(max_iter=1000).fit(X_train, y_train)
  auc = float(roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]))

  card = {
      "model": "Logistic regression for a binary outcome",
      "intended_use": "Rank cases for review; not an automated decision.",
      "data": "Synthetic training data generated for this exercise.",
      "evaluation": {"roc_auc": round(auc, 3), "threshold": 0.5, "test_rows": int(len(y_test))},
      "limitations": "Synthetic data; no fairness or drift checks.",
      "monitoring": "Track score distribution and outcome rate after deployment.",
  }
  required = {"model", "intended_use", "data", "evaluation", "limitations", "monitoring"}
  assert required.issubset(card)
  assert card["evaluation"]["roc_auc"] == round(auc, 3)
  for key, value in card.items():
      print(f"{key}: {value}")
  ```

  **Explanation:** A model card records what the model is for, what data it used, how it was evaluated and where it should not be trusted. It is useful for handoff and review. The metrics in the card should be copied from the evaluation output, not estimated. Add subgroup results and data dates when the model is used on real data.

## Validation

<a id="ml-m16"></a>

- [ ] **M16** · [Use a time-based split instead of a random split](https://github.com/faizanxmulla/CS2007-machine-learning-techniques/blob/main/Additional%20topics/How%20To%20Split%20The%20Data%20Effectively.ipynb) · Medium · Time series split, leakage, temporal validation

  **Question:** Create monthly data with a trend. Compare a random train-test split with a split that trains on earlier months and tests on later months. Show both test MAE values and explain why the time-based split is the relevant one when the model will predict the future.

  **Solution**

  ```python
  import numpy as np
  import pandas as pd
  from sklearn.linear_model import LinearRegression
  from sklearn.metrics import mean_absolute_error
  from sklearn.model_selection import train_test_split

  months = np.arange(36)
  y = 100 + 2.5 * months + np.sin(months / 2) * 4
  X = pd.DataFrame({"month": months, "month_sq": months ** 2})

  X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)
  random_model = LinearRegression().fit(X_train, y_train)
  random_mae = mean_absolute_error(y_test, random_model.predict(X_test))

  cut = 27
  time_model = LinearRegression().fit(X.iloc[:cut], y[:cut])
  time_mae = mean_absolute_error(y[cut:], time_model.predict(X.iloc[cut:]))
  assert len(y[cut:]) == 9
  print("random split MAE:", round(float(random_mae), 3))
  print("time-based split MAE:", round(float(time_mae), 3))
  ```

  **Explanation:** A random split lets the model train on months that occur after some test months, which will not happen when forecasting. A time-based split trains on the past and tests on the future. The two errors can differ substantially when the series has a trend or drift. Feature engineering must also use only information available at prediction time.

<a id="ml-m17"></a>

- [ ] **M17** · [Keep groups together when splitting repeated entities](https://github.com/faizanxmulla/CS2007-machine-learning-techniques/blob/main/Additional%20topics/How%20To%20Split%20The%20Data%20Effectively.ipynb) · Medium · Group leakage, GroupKFold, repeated customers

  **Question:** Create data where each customer appears several times and the target is mostly determined by the customer. Compare ordinary cross-validation with GroupKFold, which keeps all rows of a customer in one fold. The ordinary score should be higher because the same customers appear in training and validation.

  **Solution**

  ```python
  import numpy as np
  import pandas as pd
  from sklearn.linear_model import LogisticRegression
  from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_score

  rng = np.random.default_rng(14)
  customers = np.repeat(np.arange(60), 8)
  customer_effect = rng.normal(size=60)
  y = (customer_effect[customers] + rng.normal(scale=0.2, size=len(customers)) > 0).astype(int)
  X = pd.get_dummies(pd.Series(customers, name="customer").astype(str), dtype=float)
  X["noise"] = rng.normal(size=len(customers))

  ordinary = cross_val_score(
      LogisticRegression(max_iter=1000), X, y,
      cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=0),
      scoring="roc_auc",
  )
  grouped = cross_val_score(
      LogisticRegression(max_iter=1000), X, y, groups=customers,
      cv=GroupKFold(n_splits=5),
      scoring="roc_auc",
  )
  assert ordinary.mean() > grouped.mean() + 0.1
  print("ordinary CV mean AUC:", round(float(ordinary.mean()), 3))
  print("grouped CV mean AUC:", round(float(grouped.mean()), 3))
  ```

  **Explanation:** If the same customer, patient or device appears in both training and validation data, the model can recognise the entity rather than learn a general pattern. GroupKFold keeps each group entirely in training or entirely in validation. Use the split that matches deployment: if future predictions are for new customers, validation customers should be new too.

## Label leakage

<a id="ml-m19"></a>
- [ ] **M19** · Detect a feature that leaks the label · Medium · Label leakage, single-feature AUC, permutation importance, feature timing

  **Question:** Build a synthetic late-delivery dataset with three honest features: distance, item count and express shipping. Add a refund flag that is recorded only after a delivery turns out late, so it is derived from the label. Train a random forest and record the held-out ROC AUC. Then replace the refund flag with a promotion flag that is unrelated to the label, and record the AUC again. Before looking at the model, screen each feature with its own single-feature AUC, and afterwards compare permutation importance with and without the leaky feature. Finish by writing two checks you would run before trusting a suspiciously strong feature.

  **Solution**

  ```python
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(19)
n = 4000
# Three honest features carry a weak signal about late delivery.
distance_km = rng.uniform(1, 40, n)
items = rng.integers(1, 8, n)
express = rng.integers(0, 2, n)
logit = -1.2 + 0.05 * distance_km + 0.12 * items - 0.9 * express
late = (rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(int)

# Leaky feature: a refund flag that the business only records AFTER a delivery is late.
refund_issued = np.where(late == 1, rng.uniform(size=n) < 0.9, rng.uniform(size=n) < 0.05).astype(int)
# Clean replacement: the same kind of flag, but unrelated to the label.
promo_applied = (rng.uniform(size=n) < 0.3).astype(int)

base = pd.DataFrame({"distance_km": distance_km, "items": items, "express": express})
leaky = base.assign(refund_issued=refund_issued)
clean = base.assign(promo_applied=promo_applied)

def holdout_auc(X, y):
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
    model = RandomForestClassifier(n_estimators=200, random_state=0).fit(X_tr, y_tr)
    auc = roc_auc_score(y_te, model.predict_proba(X_te)[:, 1])
    perm = permutation_importance(model, X_te, y_te, scoring="roc_auc", n_repeats=10, random_state=0)
    return auc, pd.Series(perm.importances_mean, index=X.columns).sort_values(ascending=False), (X_te, y_te)

auc_leaky, perm_leaky, (Xte_l, yte_l) = holdout_auc(leaky, late)
auc_clean, perm_clean, _ = holdout_auc(clean, late)

# Single-feature AUC is a quick screen: a lone feature that nearly separates the classes is suspect.
single = {c: max(roc_auc_score(late, leaky[c]), 1 - roc_auc_score(late, leaky[c])) for c in leaky.columns}
single_clean = max(roc_auc_score(late, promo_applied), 1 - roc_auc_score(late, promo_applied))

print("late rate:", round(float(late.mean()), 3))
print("AUC with refund_issued:", round(auc_leaky, 3))
print("AUC with promo_applied instead:", round(auc_clean, 3))
print("single-feature AUC:")
for c, v in single.items():
    print(" ", c, round(float(v), 3))
print("  promo_applied", round(float(single_clean), 3))
print("permutation importance with leak:")
print(perm_leaky.round(3).to_string())
print("permutation importance without leak:")
print(perm_clean.round(3).to_string())
```

  **Output**

  ```text
late rate: 0.463
AUC with refund_issued: 0.934
AUC with promo_applied instead: 0.603
single-feature AUC:
  distance_km 0.648
  items 0.568
  express 0.586
  refund_issued 0.928
  promo_applied 0.501
permutation importance with leak:
refund_issued    0.389
distance_km      0.006
express          0.003
items           -0.001
permutation importance without leak:
distance_km      0.069
express          0.039
items            0.022
promo_applied    0.010
```

  **Explanation:** The refund flag is created from the outcome, so it tells the model what it is supposed to predict. With it, held-out AUC is about 0.93; with an unrelated flag instead, AUC falls to about 0.60, which is the signal the honest features really carry. A random split does not catch this, because the leak is inside each row rather than shared across rows.

  Detection tips:
  - **Single-feature AUC.** Score each feature alone. The refund flag reaches about 0.93 by itself, far above the honest features, while the promotion flag is about 0.50.
  - **Timing.** Ask when the value becomes known. A refund recorded after the late delivery cannot be used to predict that delivery, however predictive it looks.
  - **Permutation importance.** When one feature dominates and the others drop to nearly zero, check that feature for leakage before celebrating.
  - **Suspiciously high scores.** A jump in validation AUC after adding one column is a reason to investigate, not a result to report.

  **Definition of Done:** both models are trained on the same split, the AUC with and without the leaky feature is recorded, and the single-feature screen and permutation importance are reported.

  **Metric check:** the leaked AUC should be well above the clean AUC, and removing the leaky feature should bring the honest features back into the importance ranking.

## Credits

- [faizanxmulla/data-science-portfolio](https://github.com/faizanxmulla/data-science-portfolio): MIT.
- [faizanxmulla/deep-learning-portfolio](https://github.com/faizanxmulla/deep-learning-portfolio): MIT.
- [faizanxmulla/CS2007-machine-learning-techniques](https://github.com/faizanxmulla/CS2007-machine-learning-techniques): no license declared; used only as a topic reference.
- [faizanxmulla/CS2008-machine-learning-practice](https://github.com/faizanxmulla/CS2008-machine-learning-practice): no license declared; used only as a topic reference.

The prompts, data, solutions and explanations were written independently for practice. Each item links to the notebook that inspired the topic.

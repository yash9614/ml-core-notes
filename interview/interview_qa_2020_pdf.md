# Interview Q&A from a 2020 Data Science Interview Compilation

Answered questions drawn from a 2020 compilation of data science interview questions. Only the machine learning questions are used here: the Machine Learning section, the ML-type questions in the Data Science, Data Analysis and Miscellaneous sections, and the "Top 100 Machine Learning Questions" appendix. Statistics questions belong to the statistics repo, and neural-network, CNN, RNN and NLP questions belong to the deep learning repo.

The answers are rewritten in our own words. Where the 2020 text is wrong, vague or out of date, the answer says so under **Correction**. Questions the repo already answers well are not repeated; the [coverage map](#coverage-map) at the end points to the existing answer.

Numbers quoted below come from [`code/22`](../code/22_interview_qa_2020_checks.py), which runs offline on synthetic or built-in data. They illustrate the ideas; they are not results from a real project.

| Section | Questions |
|---|---|
| [Foundations and learning setups](#foundations-and-learning-setups) | P1–P6 |
| [Data preparation and features](#data-preparation-and-features) | P7–P14 |
| [Regression and optimisation](#regression-and-optimisation) | P15–P19 |
| [Classification algorithms](#classification-algorithms) | P20–P26 |
| [Ensembles and trees](#ensembles-and-trees) | P27–P30 |
| [Unsupervised learning](#unsupervised-learning-and-association-rules) | P31–P33 |
| [Recommender systems](#recommender-systems) | P34–P37 |
| [Evaluation and validation](#evaluation-and-validation) | P38–P43 |
| [Deployment, scale and maintenance](#deployment-scale-and-maintenance) | P44–P48 |
| [Short scenario and calculation questions](#short-scenario-and-calculation-questions) | P49–P54 |

## Foundations and learning setups

### P1. What are parametric and non-parametric models?

A **parametric** model assumes a fixed functional form, so it has a fixed number of parameters no matter how much data you add. Linear regression, logistic regression and a linear SVM are parametric: once the coefficients are known, the training rows are no longer needed.

A **non-parametric** model lets the complexity grow with the data. KNN keeps all training rows; a decision tree can keep adding splits. They are more flexible but need more data and are easier to overfit.

**Correction:** the compilation lists "topic models using latent Dirichlet analysis" as non-parametric. LDA has a fixed number of topics chosen in advance, so it is usually described as a parametric generative model. Better non-parametric examples are KNN, decision trees, kernel SVM and Gaussian processes.

See also [01 ML landscape](../notes/01-ml-landscape.md#parametric-vs-non-parametric).

### P2. What is semi-supervised learning?

The training data has a small labelled part and a large unlabelled part. The unlabelled rows help describe the shape of the data, and the labelled rows tie that shape to the classes. Typical methods are self-training (label confident unlabelled rows and retrain), label propagation through a similarity graph, and consistency methods. It helps when labels are expensive, for example medical images that need an expert.

**Correction:** the compilation says unsupervised learning "uses no training data". It uses training data; it just has no labels.

### P3. What is the difference between generative and discriminative models?

- A **discriminative** model learns the boundary between classes directly, i.e. $P(y \mid x)$. Logistic regression, SVMs, trees and neural networks are discriminative.
- A **generative** model learns how the data is produced, i.e. $P(x \mid y)$ and $P(y)$, and uses Bayes' rule to get $P(y \mid x)$. Naive Bayes, LDA (linear discriminant analysis) and Gaussian mixtures are generative. Because they model the data itself, they can also generate new samples, handle missing inputs, and give a density that can flag outliers.

Discriminative models usually win on classification accuracy when there is enough data; generative models can be better with little data if their assumptions hold. See [15 discriminant analysis](../notes/15-discriminant-analysis.md) and [06 naive Bayes](../notes/06-naive-bayes.md).

### P4. How is KNN different from K-means?

| | KNN | K-means |
|---|---|---|
| Type | supervised (classification or regression) | unsupervised (clustering) |
| Needs labels | yes | no |
| What "k" means | number of neighbours that vote | number of clusters |
| Output | a label or value for a new point | a cluster assignment for every point |

They share the use of distances, which is why both need scaled features, but they answer different questions.

**Correction:** the compilation says K-means needs "a threshold". It needs the number of clusters $k$, not a threshold.

### P5. What is a decision boundary?

The surface in feature space that separates the regions a classifier assigns to different classes. If it is a hyperplane, the classes are linearly separable by that model. Logistic regression and linear SVM give linear boundaries; KNN, kernel SVM and trees give non-linear ones. Plotting the boundary on two features is a quick way to see underfitting (too simple) or overfitting (jagged, following single points).

### P6. What is the difference between data mining and machine learning?

Data mining is the broader process of finding useful patterns in large datasets: association rules, clustering, anomaly detection, and prediction. Machine learning is the set of algorithms that learn from data. Data mining often uses ML algorithms, but it also includes database and pattern-discovery techniques. In interviews, treat the distinction as loose; the useful point is that data mining is about discovering patterns, while ML is about learning a predictive or descriptive model.

## Data preparation and features

### P7. What is a feature vector?

An ordered list of numbers that describes one object for a model, for example $[\text{age}, \text{income}, \text{is\_member}]$. Text, categories and dates must be turned into numbers (one-hot encoding, TF-IDF, date parts) before they can go into a feature vector. A dataset is then a matrix with one feature vector per row.

### P8. Why does one-hot encoding increase dimensionality while label encoding does not?

Label encoding maps each category to one integer in a single column, so the column count stays the same. One-hot encoding creates one new binary column per category (or one fewer with a dropped reference level), so a column with 50 categories becomes up to 50 columns. Label encoding is fine for ordered categories in tree models, but for linear and distance-based models the integer codes invent an order and spacing that do not exist, so one-hot is safer for unordered categories. See [feature engineering](../notes/codebasics/feature-engineering.md).

### P9. Should a categorical variable ever be treated as continuous?

Only when it is **ordinal** and the spacing between levels is meaningful, for example a 1–5 rating. Even then, check that treating it as a number helps on validation data. For nominal categories (city, colour) the numeric codes are arbitrary, so use one-hot, target or frequency encoding instead.

### P10. What is binarizing, and when is it useful?

Binarizing turns a numeric feature into 0/1 using a threshold: values above the threshold become 1, the rest 0 (`sklearn.preprocessing.Binarizer`). It is useful when only "present or not" matters, for example whether a customer made any purchase, or for count features in text that you want as presence flags (Bernoulli naive Bayes). It throws away information, so use it only when the threshold is meaningful.

### P11. What is TF-IDF vectorization?

TF-IDF turns documents into numeric vectors. For term $t$ in document $d$:

$$
\text{tf-idf}(t, d) = \text{tf}(t, d) \times \log\frac{N}{\text{df}(t)}
$$

- **tf** is how often the term appears in the document.
- **df** is how many of the $N$ documents contain the term. A term that appears everywhere (like "the") gets a weight near zero; a rare, distinctive term gets a high weight.

The result is a sparse matrix that works well with linear models and naive Bayes for spam filtering, topic tagging and search. Fit the vectorizer on the training documents only, to avoid leakage.

### P12. What is the Box-Cox transformation?

A family of power transforms that makes a positive, skewed variable more symmetric:

$$
y^{(\lambda)} = \begin{cases} \dfrac{y^{\lambda} - 1}{\lambda} & \lambda \ne 0 \\ \ln y & \lambda = 0 \end{cases}
$$

$\lambda$ is chosen from the data, usually by maximum likelihood. In [`code/22`](../code/22_interview_qa_2020_checks.py) a log-normal variable has skewness 3.73 before the transform and about 0.00 after it ($\lambda \approx 0$, i.e. close to a log transform).

- It needs **strictly positive** values. For data with zeros or negatives use the Yeo-Johnson transform.
- It is often applied to skewed **features**; it can also be applied to a regression **target** when residuals are skewed.
- Fit $\lambda$ on the training data only.

**Correction:** the compilation describes Box-Cox only as a way to "transform non-normal dependent variables into a normal shape" so that "a broader number of tests" can be run. It reduces skewness and can stabilise variance, but it does not guarantee normality, and it is used on features as well as targets.

### P13. How do you treat outliers?

1. **Find them:** box plots, scatter plots, z-scores, the IQR rule (outside $Q_1 - 1.5\,\text{IQR}$ to $Q_3 + 1.5\,\text{IQR}$), or model-based detectors such as Isolation Forest.
2. **Decide what they are.** An outlier can be an error (sensor fault, typing mistake), a rare but real event (fraud, a very large order), or a sign of a different population. Not every extreme value is an error.
3. **Treat them** according to that decision:
   - correct or drop clear errors;
   - cap (winsorize) at a percentile or IQR limit;
   - transform skewed features (log, Box-Cox);
   - use robust models or losses (Huber regression, tree models);
   - keep them if they are real and important, and report results with and without them.

Choose thresholds on the training data only. Removing outliers before splitting leaks information ([Spot the Bug S13](case_study_interview_qa.md)).

**Correction:** the compilation lists "standardize the feature" as a way to treat outliers. Standardising rescales the column but leaves the outliers just as extreme relative to the rest; robust scaling (median and IQR) is less affected by them.

### P14. Variables with more than 30% missing values: what do you do?

There is no fixed percentage rule. Work through these questions:

1. **Why is it missing?** If missingness itself carries information (for example, a field left blank by a certain customer type), add a missing-indicator column.
2. **How much signal is left?** Check the feature's relationship with the target on the non-missing rows.
3. **Can it be imputed reliably?** Median or mode imputation, KNN imputation, or model-based imputation (iterative imputer) can work if other columns predict the missing values.
4. **Drop only if** the column is mostly empty, weakly related to the target, or cannot be collected at prediction time.

Dropping rows is only sensible when few rows are affected and the missingness is random; otherwise it biases the sample. Fit imputers on the training data only. See [M1–M3 in the advanced round](ml_interview_qa_advanced.md#data-preparation-and-leakage).

**Correction:** the compilation suggests that for a large dataset you can "simply remove the rows with missing data". That is safe only if the missingness is unrelated to the values; with informative missingness it biases results. It also calls the mean "the average of the rest of the data", which is fine, but the median is safer for skewed columns.

## Regression and optimisation

### P15. What are the drawbacks of the linear model?

- It assumes a linear relationship between features and target (unless you add transformed features).
- Plain linear regression is not suited to binary or count targets; use logistic or Poisson regression.
- It is sensitive to outliers, because it minimises squared error.
- Coefficients become unstable with strong multicollinearity.
- It assumes independent errors with constant variance for valid inference.
- It cannot extrapolate safely outside the training range.

It is still a strong, interpretable baseline, and with good features it can beat complex models ([17 end-to-end projects](../notes/17-end-to-end-ml-projects.md)).

**Correction:** the compilation says linear models have "overfitting or underfitting problems that it can't solve", and elsewhere that "you can't vary the model flexibility of a linear model". Both are wrong: flexibility can be changed with polynomial or spline features, and overfitting is controlled with ridge, lasso or elastic net.

### P16. OLS is to linear regression as maximum likelihood is to logistic regression. Explain.

Both are ways to choose parameters.

- **Ordinary least squares** picks the coefficients that minimise the sum of squared residuals. If the errors are normal, this is the same as maximum likelihood.
- **Maximum likelihood** picks the parameters that make the observed data most probable. Logistic regression has no closed-form least-squares solution, so it is fitted by maximising the Bernoulli likelihood, which is the same as minimising log loss.

See [14 regression inference](../notes/14-regression-inference-and-diagnostics.md) and [04 logistic regression](../notes/04-logistic-regression.md).

### P17. When is ridge preferable to lasso?

- **Ridge** when many features have small or medium effects, or when features are strongly correlated: it shares the weight among correlated features.
- **Lasso** when you expect a few features to matter and want the rest set to zero (feature selection). With correlated features it tends to keep one and drop the others, somewhat arbitrarily.
- **Elastic net** when both apply.

In [`code/22`](../code/22_interview_qa_2020_checks.py), two almost identical features share the ridge weight (about 1.70 and 1.28), while lasso puts most of the weight on one (about 2.66 and 0.22). See [03 regularization](../notes/03-regularization.md).

### P18. What is the difference between regularisation and normalisation?

- **Normalisation / scaling** changes the **data**: it puts features on comparable scales (min-max scaling, standardisation). It matters for distance-based, margin-based and gradient-based models, and for penalised models.
- **Regularisation** changes the **objective**: it adds a penalty on the size of the coefficients (L1, L2) so the model is simpler and less likely to overfit.

They are related: a penalty treats coefficients equally only if the features are on similar scales, so penalised models need scaled features.

### P19. Batch gradient descent vs stochastic gradient descent

| | Batch GD | Mini-batch GD | Stochastic GD |
|---|---|---|---|
| Rows per update | all | a small batch (e.g. 32) | one |
| Gradient | exact, smooth | noisy | very noisy |
| Updates per epoch | 1 | rows / batch size | rows |
| Use | small data | default in practice | streaming / very large data |

In [`code/22`](../code/22_interview_qa_2020_checks.py) all three reach the same solution on a small linear regression, but batch GD makes 60 updates, mini-batch 960 and SGD 30,000. The noise in SGD can help escape shallow traps, but the learning rate usually has to be reduced over time so it settles.

**Correction:** the compilation calls batch GD "big, slow steps" and SGD "small, quick steps". The step size is set by the learning rate, not by the method; the real difference is how many rows are used to estimate each gradient and how noisy that estimate is.

## Classification algorithms

### P20. What is "naive" in naive Bayes?

The assumption that features are conditionally independent given the class. This lets the joint likelihood factor into a product of per-feature likelihoods. The assumption is rarely true, but the classifier often ranks classes well anyway. See [06 naive Bayes](../notes/06-naive-bayes.md).

### P21. What are support vectors?

The training points that lie on the margin or inside it. They alone determine the position of the separating hyperplane; moving or removing other points does not change it. See [07 SVM](../notes/07-svm.md#from-the-reference-course-margins-svr-and-kernels).

### P22. What is a convex hull, and how does it relate to SVM?

The convex hull of a set of points is the smallest convex shape that contains them, like a rubber band around the points. For two linearly separable classes, the maximum-margin hyperplane is the plane halfway between the nearest points of the two hulls, in the direction of the shortest line joining the hulls. It is a geometric way to see why the support vectors, which sit on the hulls, define the margin.

### P23. Random forest vs SVM: when would you use each?

| | Random forest | SVM |
|---|---|---|
| Feature scaling | not needed | required |
| Non-linear boundaries | yes, through splits | yes, through kernels |
| Many rows | scales well | kernel SVM becomes slow (roughly quadratic or worse in rows) |
| Many sparse features (text) | weaker | linear SVM is strong |
| Interpretation | feature importance, though biased toward high-cardinality features | weights for linear kernels only |
| Tuning | few sensitive settings | `C`, kernel, `gamma` matter a lot |

**Correction:** the compilation says SVMs "can't" determine feature importance and are always slower. Linear SVMs have coefficients that show feature influence, and permutation importance works for any model. Speed depends on the data size and kernel.

### P24. Why use Euclidean distance rather than Manhattan distance in KNN or K-means?

You can use either; the choice depends on the data.

- **Euclidean** is the straight-line distance, $\sqrt{\sum_j (a_j - b_j)^2}$. It is the default.
- **Manhattan** sums absolute differences, $\sum_j |a_j - b_j|$. It is less sensitive to single large differences and can work better in high dimensions or on grid-like data.

For the points $(1, 3)$ and $(2, 5)$: Euclidean $= \sqrt{5} \approx 2.236$, Manhattan $= 3$ ([`code/22`](../code/22_interview_qa_2020_checks.py)). Both work in any number of dimensions, and both need scaled features.

**Correction:** the compilation says Manhattan distance "has dimension restrictions" and cannot be used in any space. That is false; it is defined in any dimension.

### P25. How do you choose a classifier?

There is no single best algorithm. A practical order:

1. Understand the data: size, number and type of features, noise, imbalance, missing values.
2. Set the constraints: latency, memory, interpretability, retraining frequency.
3. Start with simple baselines (logistic regression, a small tree).
4. Try a few families: linear models, KNN, naive Bayes, trees, random forest, gradient boosting, SVM.
5. Compare them with cross-validation on the metric that matches the business cost.
6. Tune hyperparameters (grid, random or Bayesian search) inside cross-validation.

Rule of thumb: with little data, prefer simpler, higher-bias models; with lots of data, flexible models can pay off. See [algorithm comparison](../docs/ML_ALGORITHM_COMPARISON.md).

**Correction:** the compilation says "Naive Bayes works best when the training set is large". It is the opposite in spirit: naive Bayes has high bias and low variance, so it is relatively strong with **small** data and is often overtaken by flexible models as data grows.

### P26. How would you design an email spam filter?

1. **Define the goal and cost:** a false positive (a real email sent to spam) is usually worse than a false negative, so favour precision.
2. **Collect labelled emails** (spam / not spam), keeping time order in mind because spam changes.
3. **Features:** TF-IDF or bag-of-words on subject and body, sender reputation, links, attachments, header checks.
4. **Split by time:** train on older emails, test on newer ones.
5. **Models:** naive Bayes or logistic regression are strong, fast baselines; linear SVM also works well on sparse text.
6. **Evaluate** with precision, recall, F1 and PR curves; choose the threshold by the cost of errors.
7. **Deploy and monitor:** track the spam rate and user "not spam" reports, and retrain as spam patterns drift.

**Correction:** the compilation picks the model "with the highest accuracy". Accuracy is a weak choice when classes are imbalanced or error costs differ.

## Ensembles and trees

### P27. What are the steps in building a decision tree?

1. Start with all training rows at the root.
2. For every feature and candidate split, compute the impurity of the children (Gini or entropy for classification, variance for regression).
3. Choose the split with the largest impurity reduction. When the impurity is entropy, that reduction is the information gain.
4. Repeat on each child.
5. Stop when a node is pure, too small, or at the depth limit; or grow fully and prune afterwards.

See [08 decision trees](../notes/08-decision-trees.md#from-the-reference-course-information-gain-numeric-splits-and-regression-trees).

### P28. What is pruning, and how is it done?

Pruning removes branches that do not improve generalisation, which reduces overfitting.

- **Pre-pruning** stops growth early: `max_depth`, `min_samples_leaf`, `min_samples_split`.
- **Post-pruning** grows the tree fully, then removes subtrees. **Reduced-error pruning** replaces a subtree by a leaf if validation accuracy does not drop. **Cost-complexity pruning** (`ccp_alpha` in sklearn) penalises the number of leaves and picks the penalty by cross-validation.

### P29. Are 50 small trees better than one large tree?

Usually yes, if the small trees are combined well. A single deep tree has low bias but high variance. Averaging many decorrelated trees (a random forest) keeps the low bias and cuts the variance. Boosting many shallow trees reduces bias step by step. A forest is not always better: it is less interpretable, and on very small or very noisy data the gain can be small.

### P30. A random forest with 10,000 trees has training error 0 and validation error 34%. What happened?

The model fits the training data perfectly but generalises badly, so look for overfitting or a mismatch between training and validation data.

**Correction:** the compilation blames the large number of trees. Adding trees to a random forest does not cause overfitting; it reduces the variance of the average and then levels off. Overfitting in a forest comes from trees that are too deep or leaves that are too small, from leakage, or from validation data that differs from training data. In [`code/22`](../code/22_interview_qa_2020_checks.py) raising the number of trees from 10 to 200 leaves test accuracy unchanged (0.871), while limiting depth changes the train/test gap. The fix is to tune `max_depth`, `min_samples_leaf` and `max_features`, not just the number of trees.

## Unsupervised learning and association rules

### P31. What are unsupervised learning techniques?

- **Clustering:** K-means, hierarchical, DBSCAN, Gaussian mixtures.
- **Dimensionality reduction:** PCA, kernel PCA, ICA, t-SNE, UMAP.
- **Association rule mining:** finding items that occur together.
- **Anomaly detection:** Isolation Forest, LOF.
- **Density estimation and topic models.**

### P32. What is association rule mining?

It finds rules of the form "if $A$ then $C$" in transaction data, for example {bread} $\Rightarrow$ {butter}. Three measures:

$$
\text{support}(A \Rightarrow C) = P(A \cup C), \qquad
\text{confidence}(A \Rightarrow C) = \frac{P(A \cup C)}{P(A)}, \qquad
\text{lift}(A \Rightarrow C) = \frac{\text{confidence}(A \Rightarrow C)}{P(C)}
$$

- **Support:** how often the items appear together.
- **Confidence:** how often $C$ appears when $A$ does.
- **Lift:** how much more often than chance; lift $> 1$ means a positive association.

Algorithms such as Apriori and FP-growth find frequent itemsets first, then form rules. In [`code/22`](../code/22_interview_qa_2020_checks.py) the rule {apple, banana} $\Rightarrow$ {grape} has confidence 0.75 but lift only 1.07, because grape is common anyway.

### P33. Two rules {banana, apple} $\Rightarrow$ {grape} and {apple, orange} $\Rightarrow$ {grape} are relevant. What else must be true?

{grape, apple} must be a frequent itemset. Every subset of a frequent itemset is frequent (the downward-closure property), and {grape, apple} is a subset of {banana, apple, grape}. Nothing follows about {banana, orange} or about confidence in the other direction.

## Recommender systems

### P34. What is a recommender system?

A system that predicts which items a user will like, and ranks them. Examples: product recommendations on shopping sites, movie or music suggestions, and "people who bought this also bought". The main families are collaborative filtering, content-based filtering and hybrids.

### P35. Collaborative filtering vs content-based filtering

| | Collaborative filtering | Content-based |
|---|---|---|
| Uses | interactions of many users (ratings, purchases, clicks) | item features (genre, text, category) and the user's history |
| Idea | users who agreed in the past will agree again; or items liked by the same users are similar | recommend items similar to those the user liked |
| Strength | finds surprising links without knowing item features | works for new items if their features are known |
| Weakness | **cold start** for new users and new items; sparse data | limited novelty; needs good item features |

- **User-based** collaborative filtering finds similar users and recommends what they liked.
- **Item-based** collaborative filtering finds items similar to those the user liked. It is stable and easy to precompute, and is the usual basis of "customers who bought this also bought" style lists.

Hybrid systems combine both, and matrix factorisation learns latent user and item vectors from the interaction matrix.

### P36. Which similarity measures are used in recommenders?

- **Cosine similarity:** angle between two rating vectors; ignores vector length.
- **Pearson correlation:** cosine similarity after subtracting each user's (or item's) mean, which corrects for users who rate high or low overall.
- **Jaccard similarity:** for binary data such as purchases, the share of items in common.

In [`code/22`](../code/22_interview_qa_2020_checks.py) item B is most similar to item A (cosine 0.754), and the predicted rating of a user for B, a similarity-weighted average over the items that user rated, is 4.55.

### P37. How would you build and evaluate a recommender for a company?

1. Clarify the goal: clicks, purchases, watch time, retention. These can conflict.
2. Check the data: explicit ratings or implicit feedback (views, purchases), sparsity, new users and items.
3. Start with baselines: most popular items, then item-based collaborative filtering.
4. Move to matrix factorisation or hybrid models if needed.
5. Evaluate offline with a time-based split and ranking metrics: precision@k, recall@k, MAP, NDCG. Rating error (RMSE) matters only if ratings are the goal.
6. Test online with an A/B test on the business metric, and watch diversity and novelty.

## Evaluation and validation

### P38. What is the difference between a validation set and a test set?

- **Training set:** fits the model.
- **Validation set:** compares models, tunes hyperparameters and chooses thresholds.
- **Test set:** used once at the end to estimate performance on unseen data.

If you tune on the test set, its score becomes optimistic. Cross-validation can replace a fixed validation set. See [S20 tuning on the test set](case_study_interview_qa.md).

### P39. How much data should go to training, validation and test?

There is no fixed rule. Common choices are 60/20/20 or 80/20 with cross-validation on the training part. A small test set gives a noisy estimate; a small training set gives an unstable model. With little data, prefer cross-validation over a fixed validation set. With time-ordered data, split by time. With grouped data (several rows per customer), split by group.

### P40. False positives and false negatives: which matters more?

It depends on the cost of each error.

| Situation | Costlier error | Favour |
|---|---|---|
| Spam filter | false positive (real mail lost) | precision |
| Cancer screening | false negative (missed disease) | recall / sensitivity |
| Fraud alert that blocks a card | false positive annoys customers; false negative loses money | balance by cost |
| Search or recommendations | irrelevant results shown | precision at k |

**Correction:** the compilation's examples are reasonable but easy to misread. Its false-positive example is a patient without cancer who is predicted positive and then given chemotherapy, where the false positive causes real harm. So the costlier error depends on the action that follows the prediction, not only on the disease. State the action and its cost before choosing precision or recall.

### P41. Why can 96% accuracy be a bad result?

If only 4% of cases are positive, a model that always predicts "negative" is 96% accurate but finds no positive cases. In [`code/22`](../code/22_interview_qa_2020_checks.py) that model has accuracy 0.960, recall 0.000 and F1 0.000. A useful model in the same simulation has accuracy 0.970, recall 0.750, precision 0.600 and F1 0.667. Report recall (sensitivity), specificity, precision, F1, balanced accuracy or PR-AUC, and look at the confusion matrix. See [class imbalance](../notes/class-imbalance.md).

### P42. What is the relationship between true positive rate and recall?

They are the same quantity: $\text{TPR} = \text{recall} = \text{sensitivity} = \dfrac{TP}{TP + FN}$. ROC curves plot TPR against the false positive rate.

### P43. How can learning curves help build a better model?

A learning curve plots training and validation error against the number of training rows.

- **High bias:** both errors are high and close together. More data will not help much; use a more flexible model or better features.
- **High variance:** training error is low but validation error is much higher. More data, regularisation or a simpler model can help.

In [`code/22`](../code/22_interview_qa_2020_checks.py), a degree-1 fit ends with training MSE 0.567 and validation MSE 0.581 (both high: high bias). A degree-12 fit with only 12 training rows has training MSE 0.002 but a huge validation error; with 240 rows its validation MSE falls to 0.106 (high variance that more data reduces).

## Deployment, scale and maintenance

### P44. How regularly must a model be updated?

When there is evidence that it has degraded or the world has changed:

- monitoring shows data drift, concept drift or a drop in the metric;
- the data source, features or business rules change;
- the target is seasonal or non-stationary;
- new labelled data has accumulated.

Retrain on a schedule (for example weekly) or when a trigger fires, validate the new model against the current one, and roll it out gradually. See [18 production ML and monitoring](../notes/18-production-ml-and-monitoring.md).

### P45. How do you maintain a deployed model?

The compilation summarises it as monitor, evaluate, compare, rebuild:

1. **Monitor** inputs, predictions, latency and errors.
2. **Evaluate** performance when labels arrive.
3. **Compare** the current model with candidate retrained models.
4. **Rebuild** and redeploy the best one, keeping the old version for rollback.

Also version data, code and models, and keep a record of which model served which period.

### P46. What are canary and blue-green deployments?

- **Blue-green:** two identical environments. The new version is deployed and tested on the idle one, then all traffic is switched over at once. Rollback is a switch back. It needs double the resources during the switch.
- **Canary:** the new version receives a small share of traffic (for example 5–10%). If metrics and errors look healthy, the share is increased step by step; if not, traffic goes back to the old version. It limits the blast radius but takes longer.

For models, also compare prediction quality, not just errors and latency, and consider **shadow deployment**, where the new model scores live traffic without affecting users.

### P47. The dataset is 10 GB but the machine has 4 GB of RAM. What do you do?

1. **Use less memory per value:** smaller dtypes (`float32`, `int8`, `category`), and read only the needed columns.
2. **Process in chunks:** `pandas.read_csv(..., chunksize=...)`, or out-of-core tools such as Dask, Polars lazy mode or DuckDB.
3. **Train incrementally:** models with `partial_fit` (SGDClassifier/SGDRegressor, MultinomialNB, MiniBatchKMeans) learn from batches. For neural networks, stream batches from disk.
4. **Sample** if the data is redundant, keeping the class balance.
5. **Use a bigger machine or distributed computing** if the above is not enough.

**Correction:** the compilation says a NumPy array "doesn't load the complete dataset in memory". A normal NumPy array is in memory. Memory mapping (`np.memmap`, or `mmap_mode` when loading) lets you index an array stored on disk without loading all of it. It also suggests `partial_fit` for SVM; `SVC` has no `partial_fit`, but `SGDClassifier` with `loss="hinge"` gives a linear SVM that does.

### P48. What is a learning rate, and what happens if it is wrong? (gradient descent convergence)

Gradient descent does not always reach the same point. With a convex loss (linear and logistic regression) it reaches the global minimum if the learning rate is suitable. With non-convex losses (neural networks) it can stop at different local minima or saddle points depending on the starting point. A learning rate that is too high can overshoot and diverge; one that is too low converges very slowly.

## Short scenario and calculation questions

### P49. Entropy of the target [0, 0, 0, 1, 1, 1, 1, 1]

Five of the eight values are 1 and three are 0:

$$
H = -\left(\frac{5}{8}\log_2\frac{5}{8} + \frac{3}{8}\log_2\frac{3}{8}\right) \approx 0.954 \text{ bits}
$$

Checked in [`code/22`](../code/22_interview_qa_2020_checks.py).

**Correction:** the compilation says "the target variable, in this case, is 1 (the last)". The target is the whole list of eight labels, not its last value. Its formula is also printed with the logarithm missing from the first term; the formula above is the correct one.

### P50. Predict the probability of death from heart disease using age, gender and cholesterol. Which algorithm?

Logistic regression: the target is binary and the question asks for a **probability**, which logistic regression gives directly and interpretably. Other classifiers can work, but some need calibration to give good probabilities.

### P51. You identified four individual types and want to find users similar to each type. Which algorithm?

K-means with $k = 4$: assign each user to the nearest of the four types, or cluster all users into four groups and compare the centroids with the types. If the four types are labelled examples, KNN-style assignment to the nearest type is the direct answer.

### P52. Euclidean distance in Python

```python
import math
plot1, plot2 = [1, 3], [2, 5]
d = math.sqrt(sum((a - b) ** 2 for a, b in zip(plot1, plot2)))   # 2.236
# or: numpy.linalg.norm(numpy.subtract(plot1, plot2))
```

### P53. FizzBuzz from 1 to 50

```python
for x in range(1, 51):
    if x % 15 == 0:
        print("FizzBuzz")
    elif x % 3 == 0:
        print("Fizz")
    elif x % 5 == 0:
        print("Buzz")
    else:
        print(x)
```

**Correction:** the compilation's code loops over `range(51)`, which starts at 0, and its final `else` prints "fizzbuzz" instead of the number.

### P54. Which cross-validation should you use for time series?

Forward-chaining (rolling or expanding window) validation: train on the past and validate on the next period, then move forward. Never shuffle, because that lets the model learn from the future. See [M27 walk-forward vs blocked CV](ml_interview_qa_advanced.md#validation-tuning-and-metrics) and [20 time series basics](../notes/20-time-series-basics-for-ml.md).

## Coverage map

Questions from the compilation that the repo already answers. "ML", "DS", "DA" and "Misc" are the compilation's sections; "T100" is its Top 100 appendix.

| Compilation question | Already answered in |
|---|---|
| ML Q1–Q3 what is ML, supervised, unsupervised; T100 Q1, Q3, Q25, Q44 | [codebasics B1–B3](codebasics_interview_qa_answers.md), [01 ML landscape](../notes/01-ml-landscape.md) |
| DS Q3, T100 Q8 bias-variance | [overfitting](../notes/overfitting-underfitting.md), [StrataScratch concepts](../notes/stratascratch_ml_concepts.md) |
| DS Q4 confusion matrix; DS Q25 ROC; T100 Q13, Q24, Q32, Q33, Q35, Q87 | [12 metrics](../notes/12-metrics-and-validation.md) |
| DS Q17–Q19 overfitting, regularisation; T100 Q4, Q26, Q55 | [overfitting](../notes/overfitting-underfitting.md), [03 regularization](../notes/03-regularization.md) |
| DS Q19, T100 Q14 L1 vs L2 | [codebasics B9](codebasics_interview_qa_answers.md) |
| DA Q11–Q12 validation vs test, cross-validation; T100 Q5, Q61 | [12 metrics](../notes/12-metrics-and-validation.md), [M25](ml_interview_qa_advanced.md#validation-tuning-and-metrics) |
| ML Q6 PCA; Misc Q8 dimensionality reduction; T100 Q23, Q40, Q46 | [11 PCA](../notes/11-anomaly-and-pca.md), [M19–M21](ml_interview_qa_advanced.md#dimensionality-reduction-and-feature-selection) |
| ML Q7–Q9 SVM; T100 Q39, Q47, Q65 | [07 SVM](../notes/07-svm.md) |
| ML Q10, Q24–Q27 ensembles, random forest; Misc Q2; T100 Q7, Q31 | [09 ensembles](../notes/09-ensembles.md) |
| ML Q11–Q13 decision trees, entropy, pruning; T100 Q36, Q37, Q76, Q95 | [08 decision trees](../notes/08-decision-trees.md) |
| ML Q14 logistic regression; ML Q15 linear regression | [04](../notes/04-logistic-regression.md), [02](../notes/02-linear-regression.md) |
| ML Q17 regression vs classification | [codebasics B3](codebasics_interview_qa_answers.md) |
| ML Q20 outliers; T100 Q11, Q74 | P13 above, [EDA book note](../docs/book_notes/practical_statistics_for_data_scientists/01-eda-for-features.md) |
| ML Q21 project steps; T100 Q41, Q82 | [lifecycle](../notes/codebasics/ml-project-lifecycle.md) |
| ML Q22 missing values; T100 Q6 | [M1–M3](ml_interview_qa_advanced.md#data-preparation-and-leakage) |
| ML Q23 number of clusters | [10 clustering](../notes/10-clustering.md) |
| ML Q28 time series CV | P54 above |
| Misc Q4 feature selection; T100 Q99 feature engineering | [M22–M24](ml_interview_qa_advanced.md#dimensionality-reduction-and-feature-selection), [feature engineering](../notes/codebasics/feature-engineering.md) |
| Misc Q14 96% accuracy on cancer data | P41 above, [codebasics I9](codebasics_interview_qa_answers.md) |
| T100 Q50 ridge vs lasso; T100 Q57 VIF | P17 above, [StrataScratch concepts](../notes/stratascratch_ml_concepts.md) |
| T100 Q100 learning curves | P43 above |

Skipped as out of scope for this repo: statistics questions (sampling, p-values, CLT, hypothesis tests, eigenvalues by hand, ANOVA), deep learning and NLP questions (neural networks, CNN, RNN, backpropagation, GANs, LDA topic modelling, data augmentation for images), and general questions (cloud providers, root cause analysis, star schema, Python vs R).

# Interview Q&A from a 100-question ML compilation

The source is a compilation titled "100 Machine Learning Interview Questions and Answers", numbered 1–100. Of those 100 questions, **59 were already answered** elsewhere in this repo. The other 41 source questions are answered here as **38 new questions**, because 3 of them repeat another question in the same source. A review pass moved PDF questions 60 and 81 out of the coverage map, because the answers previously linked for them did not actually answer those questions. Every source question is traceable: new answers cite their PDF number, and the [coverage map](#already-covered-elsewhere) links the rest.

Answers are rewritten in our own words and are meant to take about 30–60 seconds to say aloud. Where the source is wrong, the correction appears either under **Correction** in the new answer or in the coverage map. **Tags:** [Conceptual] · [Numerical] · [Coding] · [Case].

[Master interview index](../INTERVIEW_QA_MASTER_INDEX.md)

| Section | Questions | Count |
|---|---|---|
| [Foundations and learning theory](#foundations-and-learning-theory) | H1–H9 | 9 |
| [Data, mathematics and probability](#data-mathematics-and-probability) | H10–H16 | 7 |
| [Models, training and evaluation](#models-training-and-evaluation) | H17–H26 | 10 |
| [Neural networks and probabilistic models](#neural-networks-and-probabilistic-models) | H27–H32 | 6 |
| [Sequence learning](#sequence-learning) | H33–H36 | 4 |
| [Promoted from the coverage map](#promoted-from-the-coverage-map) | H37–H38 | 2 |

## Foundations and learning theory

### H1. How are artificial intelligence, machine learning and deep learning related? [Conceptual]

<details><summary>Answer</summary>

**Artificial intelligence** is the broad goal of building systems that perform tasks associated with human intelligence, using learned models or hand-written rules and search. **Machine learning** is the part of AI that learns those patterns from data. **Deep learning** is the part of ML that uses neural networks with several layers to learn representations automatically. Classical ML usually needs more hand-designed features and often works well on smaller tabular datasets; deep learning tends to need more data and compute but excels on images, audio and text.

See [01 ML landscape](../notes/01-ml-landscape.md#from-the-reference-course-ai-ml-dl-and-data-science) and [classical ML vs deep learning](../notes/21-calibration-cost-multilabel-classical-vs-dl.md#4-when-classical-ml-still-wins-over-deep-learning).

*Source: PDF questions 1, 18 and 20.*

</details>

### H2. How difficult is machine learning to learn? [Conceptual]

<details><summary>Answer</summary>

It is broad, but it is learnable in stages if you combine concepts with small projects. Start with Python, Pandas and basic linear algebra, calculus and probability; then fit a baseline such as linear or logistic regression, learn to split data correctly and evaluate it, and only then move to trees, ensembles and unsupervised methods. How long this takes varies with prior experience, so there is no fixed duration.

**Correction:** the source gives a fixed timeline of about six months. That is an arbitrary estimate, not a requirement.

*Source: PDF question 2.*

</details>

### H3. Which machine learning algorithms do you know, and what is each used for? [Conceptual]

<details><summary>Answer</summary>

Group them by task. **Regression:** linear, ridge, lasso and tree-based regression predict numbers. **Classification:** logistic regression, naive Bayes, KNN, SVMs and decision trees predict labels; random forests and gradient boosting combine many trees. **Unsupervised:** K-means, hierarchical clustering and DBSCAN find groups, Gaussian mixtures model densities, and PCA reduces dimensions. Hidden Markov models handle sequences. In practice, compare a simple baseline with two or three candidates using cross-validation.

See [algorithm comparison](../docs/ML_ALGORITHM_COMPARISON.md).

*Source: PDF question 19.*

</details>

### H4. What is the difference between inductive and deductive reasoning in machine learning? [Conceptual]

<details><summary>Answer</summary>

**Induction** goes from specific examples to a general rule. Most ML is inductive: a model sees labelled emails and learns a general spam classifier, with no guarantee that every future prediction is correct. **Deduction** derives specific conclusions that necessarily follow from general rules. For example, if every transaction above a limit is flagged and one transaction is above that limit, it must be flagged. A trained decision tree is learned inductively; applying its rules to a new example resembles deduction.

**Correction:** the source presents an invalid logical claim as induction. Observing facts $A$ and $B$ does not logically prove $A \rightarrow B$; inductive conclusions are probabilistic.

*Source: PDF question 31; also covers PDF question 61.*

</details>

### H5. What are the different learning techniques in machine learning? [Conceptual]

<details><summary>Answer</summary>

The main techniques are **supervised** learning from labelled data, **unsupervised** learning from unlabelled data, and **reinforcement** learning from rewards. Other named paradigms include **semi-supervised** learning, which combines a few labels with many unlabelled rows, and **self-supervised** learning, which creates its own labels from the data, such as predicting a hidden part of the input. **Transductive** learning predicts only for a known set of unlabelled test points, whereas inductive learning builds a general rule for unseen points. **Meta-learning** learns across many tasks so the model can adapt quickly to a new task. **Active learning** lets the model choose which unlabelled examples a person should label.

*Source: PDF question 79.*

</details>

### H6. What is a genetic algorithm? [Conceptual]

<details><summary>Answer</summary>

A genetic algorithm is a population-based search method. Encode candidate solutions as individuals, score them with a fitness function, select better ones, combine them by crossover, and add small random mutations. Repeat until a stopping criterion, such as a generation limit or no further improvement. It is useful for non-differentiable or combinatorial problems, for example feature-subset or hyperparameter search. It gives no general guarantee of finding the global optimum and can be expensive because many candidates need evaluation.

*Source: PDF question 82.*

</details>

### H7. Where is pattern recognition used? [Conceptual]

<details><summary>Answer</summary>

Pattern recognition assigns inputs to categories or detects regular structure. Examples include speech recognition, optical character recognition, face and object detection in images, information retrieval, medical diagnosis, fraud detection and gene-sequence analysis. It overlaps heavily with ML: pattern recognition emphasises identifying regularities in signals and data, and it uses many of the same classifiers and clustering methods.

*Source: PDF question 83.*

</details>

### H8. What are a hypothesis and a hypothesis space in machine learning? [Conceptual]

<details><summary>Answer</summary>

A **hypothesis** is a candidate function $h$ that maps inputs to predictions. The **hypothesis space** $\mathcal{H}$ is the set of functions an algorithm can choose from; linear regression considers linear functions, while a deeper tree allows more complex piecewise-constant functions. Training searches this space for a hypothesis with low loss, often with a regularisation penalty. A space that is too small underfits; one that is too large can overfit. This differs from a statistical null hypothesis, which is a claim tested against data.

*Source: PDF question 99.*

</details>

### H9. What do epoch, entropy, bias and variance mean? [Conceptual]

<details><summary>Answer</summary>

An **epoch** is one full pass through the training data; if there are $n$ rows and batch size $b$, one epoch takes $\lceil n/b \rceil$ updates. **Entropy** measures uncertainty, $H = -\sum_k p_k \log_2 p_k$, and is zero when one class is certain. **Bias** of a model is systematic error from overly restrictive assumptions; **variance** is how much the fitted model changes when trained on a different sample. The word "bias" can also mean an intercept term or unfairness caused by unrepresentative data, so clarify which meaning is intended.

*Source: PDF question 100.*

</details>

## Data, mathematics and probability

### H10. What is the Fourier transform, and how is it used in machine learning? [Conceptual]

<details><summary>Answer</summary>

The Fourier transform rewrites a signal as a combination of sinusoidal components at different frequencies. The inverse transform reconstructs the signal. In ML, its coefficients or spectral amplitudes become features for audio, vibration sensors and periodic time series; they also help filter noise. For sampled data, use the discrete Fourier transform, usually computed efficiently with the FFT. A basic FFT loses information about when each frequency occurred, so short-time Fourier or wavelet analysis is used for signals that change over time.

*Source: PDF question 14.*

</details>

### H11. What is the difference between correlation and causation? [Conceptual]

<details><summary>Answer</summary>

**Correlation** means two variables vary together; **causation** means changing one variable changes the other. Ice-cream sales and drownings rise together largely because hot weather affects both. A correlation can come from a direct cause, reverse causation, a confounder or chance. A randomised experiment is the cleanest way to estimate a causal effect; with observational data, use causal methods such as adjustment for confounders, matching or instrumental variables, each with its own assumptions.

See [19 causal inference and uplift](../notes/19-causal-inference-and-uplift.md).

*Source: PDF question 22.*

</details>

### H12. What is a time series? [Conceptual]

<details><summary>Answer</summary>

A time series is a sequence of observations indexed in time, usually at regular intervals, such as daily sales or hourly sensor readings. It is often decomposed into trend, seasonality, cycles and noise, and nearby observations are typically correlated. For forecasting, build lag and rolling features using only past values, and validate chronologically rather than with a random shuffle.

See [20 time series basics](../notes/20-time-series-basics-for-ml.md).

*Source: PDF question 34.*

</details>

### H13. What are eigenvectors and eigenvalues? [Conceptual]

<details><summary>Answer</summary>

For a square matrix $A$, a non-zero vector $v$ is an **eigenvector** if multiplying by $A$ only scales it: $Av = \lambda v$. The scalar $\lambda$ is its **eigenvalue**. A real negative eigenvalue reverses the direction; eigenvalues of a real matrix can also be complex. Eigenvectors need not have unit length, although they are commonly normalised; if $v$ is an eigenvector, so is any non-zero multiple of it. In PCA, the eigenvectors of the covariance matrix give the principal directions, and the eigenvalues give the variance along them.

**Correction:** the source says eigenvectors are necessarily unit vectors. Unit length is only a convention.

*Source: PDF question 42.*

</details>

### H14. What is marginalisation? [Conceptual]

<details><summary>Answer</summary>

Marginalisation obtains the distribution of a subset of variables by removing the others from a joint distribution. Sum over the unwanted variables if they are discrete, $P(X=x)=\sum_y P(X=x,Y=y)$, or integrate if they are continuous. For example, summing a joint table of age group and churn over all age groups gives the overall churn probability. It is also used in Bayesian prediction to average over uncertain parameters or latent variables.

*Source: PDF question 45.*

</details>

### H15. Which Python libraries do you use for data analysis and machine learning? [Conceptual]

<details><summary>Answer</summary>

**NumPy** provides arrays and vectorised numerical computation; **Pandas** handles tabular cleaning, joins and aggregation; **SciPy** offers scientific computing, optimisation and statistical routines. **scikit-learn** covers preprocessing, classical ML, pipelines and evaluation. **Matplotlib** and **Seaborn** are common for static plots, and Plotly for interactive ones. For larger data, Polars or Dask can help; PyTorch or TensorFlow are used mainly for deep learning.

*Source: PDF question 48.*

</details>

### H16. Which probability distributions are common in machine learning? [Conceptual]

<details><summary>Answer</summary>

- **Bernoulli:** one binary outcome, the basis of binary logistic regression.
- **Binomial:** number of successes in a fixed number of independent binary trials.
- **Normal:** continuous errors and measurements; squared-error regression assumes Gaussian noise, and Gaussian naive Bayes uses it for continuous features.
- **Poisson:** counts per interval, such as support tickets per hour; used in Poisson regression.
- **Exponential:** waiting time between events in a Poisson process.
- **Uniform:** constant probability for discrete outcomes, or constant density over an interval for continuous values; often used for random sampling.
- **Multinomial:** category counts, such as word counts in multinomial naive Bayes.

**Correction:** a single coin toss is a **Bernoulli** trial (or a binomial with $n=1$). A general binomial variable can take any integer value from 0 to $n$.

*Source: PDF question 50.*

</details>

## Models, training and evaluation

### H17. Is model accuracy more important than model performance? [Case]

<details><summary>Answer</summary>

It depends on what "performance" means, so clarify first. Accuracy is one predictive metric, and it is often misleading on imbalanced data; choose a predictive metric that reflects the cost of errors. If performance means latency, throughput or memory, a slightly less accurate model may be better if it meets serving constraints. Define the business goal, set minimum requirements for predictive quality and serving cost, and compare candidate models within those constraints.

*Source: PDF question 33.*

</details>

### H18. What are the advantages and disadvantages of decision trees? [Conceptual]

<details><summary>Answer</summary>

**Advantages:** trees capture nonlinear patterns and interactions, need no feature scaling, and are easy to explain when shallow. **Disadvantages:** a single tree is unstable, because small data changes can alter its splits, and a deep tree overfits easily. Axis-aligned splits handle diagonal boundaries poorly, and regression trees cannot extrapolate. Missing-value and categorical support depends on the library and version. Control overfitting by pruning or limiting depth, or use random forests or boosting.

**Correction:** the source claims missing values do not affect tree building. Some implementations handle them natively, but that is not true of every decision tree.

*Source: PDF question 38.*

</details>

### H19. When does a linear regression fit reach its optimum? [Conceptual]

<details><summary>Answer</summary>

Ordinary least squares is optimal when the residual sum of squares is minimised. The gradient is then zero, which gives the normal equations $X^\top(y-Xw)=0$: residuals are orthogonal to every feature column, including the intercept. You can solve this directly (normally by a stable method such as QR or SVD), or use gradient descent and stop when the gradient or the improvement in loss becomes very small. For a model with an intercept, and the usual definition $R^2 = 1 - \text{RSS}/\text{TSS}$, the same solution also maximises training $R^2$, because the total sum of squares does not depend on the fit. A regularised model instead minimises the penalised objective.

*Source: PDF question 53.*

</details>

### H20. A regression coefficient changes a lot across subsets of the data. What could be wrong? [Case]

<details><summary>Answer</summary>

First check **multicollinearity** with correlations and VIF: correlated predictors make individual coefficients unstable. Also check whether subsets are too small, whether influential outliers exist, and whether the subsets differ systematically, for example by region, time or customer segment. If the relationship really differs by group, add interaction terms or fit separate models. If the problem is instability, use ridge or combine redundant features, and compare bootstrap estimates of the coefficients.

*Source: PDF question 55.*

</details>

### H21. What is incremental learning in an ensemble? [Conceptual]

<details><summary>Answer</summary>

An incremental ensemble updates itself as new data arrives instead of retraining everything from scratch. It can update existing members with methods such as `partial_fit`, grow online trees, add new members trained on recent data, or reweight and replace weaker members. Online bagging and online boosting are examples. This saves time and memory on streams and helps adapt to drift, but old patterns can be forgotten, and bad or delayed labels can degrade the model, so monitor performance over time.

*Source: PDF question 88.*

</details>

### H22. What are the components of relational evaluation techniques? [Case]

<details><summary>Answer</summary>

Relational learning deals with entities and the relationships between them, such as nodes and edges in a knowledge graph. A relational evaluation has six components:

1. **Data acquisition:** how the relational data are collected.
2. **Ground-truth acquisition:** how the correct relations or labels are obtained.
3. **Cross-validation technique:** how the data are split for evaluation, without leaking test relations into training.
4. **Query type:** what is being asked, for example predicting a missing link or a whole relation.
5. **Scoring metric:** precision, recall, accuracy, or a ranking metric such as mean reciprocal rank.
6. **Significance test:** whether a difference between systems is larger than chance.

Negative examples need care, because a missing recorded relation is not always a true negative.

*Source: PDF question 89.*

</details>

### H23. How do bias and variance apply to classification error in ensembles? [Conceptual]

<details><summary>Answer</summary>

The exact decomposition into squared bias, variance and irreducible noise applies to **squared-error loss**. For 0-1 classification loss there is no single equivalent decomposition, but the same intuition helps: bias describes systematic errors of the typical classifier, and variance describes predictions changing across training sets. Bagging averages unstable, low-bias classifiers to reduce variance, especially when their errors are not strongly correlated. Boosting combines weak learners sequentially and mainly reduces bias, although too many boosting rounds can increase variance and overfit.

*Source: PDF question 90.*

</details>

### H24. What is batch statistical learning? [Conceptual]

<details><summary>Answer</summary>

In **batch learning**, also called offline learning, the model is trained on a fixed dataset collected in advance. If new data arrives, the model is usually retrained on the old and new data together. **Online learning**, by contrast, updates the model incrementally as observations arrive. This is different from the size of a gradient-descent update: a model trained offline can still use full-batch, mini-batch or stochastic gradient descent.

**Correction:** the source answers this by defining gradient-descent variants, which describe how updates are computed, not the offline-versus-online learning setup. See [01 ML landscape](../notes/01-ml-landscape.md#batch-vs-online).

*Source: PDF question 92.*

</details>

### H25. What is PAC learning? [Conceptual]

<details><summary>Answer</summary>

**Probably approximately correct (PAC)** learning is a framework for deciding whether a class of concepts can be learned efficiently. Given accuracy parameter $\varepsilon$ and confidence parameter $\delta$, a learner should, with probability at least $1-\delta$ over the training sample, output a hypothesis whose true error is at most $\varepsilon$. The required sample size and running time should be polynomial in $1/\varepsilon$, $1/\delta$ and the input size. For a finite hypothesis space in the realisable case, any consistent learner is PAC if the sample size is at least $\frac{1}{\varepsilon}\left(\ln|\mathcal{H}|+\ln\frac{1}{\delta}\right)$.

*Source: PDF question 96.*

</details>

### H26. How do PCA, kernel PCA and ICA differ? [Conceptual]

<details><summary>Answer</summary>

**PCA** finds orthogonal linear directions ordered by variance; its components are uncorrelated, and it is used for compression and denoising. **Kernel PCA** performs PCA implicitly in a feature space defined by a kernel, capturing nonlinear structure, but it is more expensive on large datasets. **ICA** looks for components that are statistically independent, not just uncorrelated, which helps separate mixed signals, such as separating overlapping audio sources. ICA components are not ordered by variance, and standard ICA assumes at most one Gaussian source.

See [11 anomaly detection and PCA](../notes/11-anomaly-and-pca.md).

*Source: PDF question 97.*

</details>

## Neural networks and probabilistic models

### H27. What is a perceptron? [Conceptual]

<details><summary>Answer</summary>

A perceptron is a linear binary classifier. It computes $z = w^\top x + b$ and predicts $+1$ or $-1$ from the sign. When it misclassifies a training example, it updates $w \leftarrow w + \eta y x$ (and similarly the bias). It is guaranteed to converge if the data is linearly separable, but it cannot solve problems such as XOR and does not output probabilities. Stacking perceptron-like units with nonlinear activations gives a multilayer perceptron.

*Source: PDF question 84.*

</details>

### H28. What is the difference between a multilayer perceptron and a Boltzmann machine? [Conceptual]

<details><summary>Answer</summary>

A **multilayer perceptron (MLP)** is a feed-forward neural network: input passes through one or more hidden layers with nonlinear activations to an output layer, and it is usually trained by backpropagation for supervised prediction. A **Boltzmann machine** is a stochastic generative model with visible and hidden units and symmetric connections. It defines an energy-based probability distribution and can learn the distribution of unlabelled data. A restricted Boltzmann machine removes connections within the visible layer and within the hidden layer to make training easier.

**Correction:** the source describes a Boltzmann machine as a tool for optimising another model's weights. Its main purpose is to model a probability distribution.

*Source: PDF question 25.*

</details>

### H29. What is the vanishing gradient problem? [Conceptual]

<details><summary>Answer</summary>

Vanishing gradients occur when backpropagated gradients become extremely small, so early layers, or distant steps in a recurrent network, learn very slowly or stop learning. It happens because backpropagation multiplies many derivatives; sigmoid and tanh derivatives are often well below 1, especially in their saturated regions. The opposite problem, exploding gradients, makes updates unstable. The correct term is the **vanishing gradient problem**; it is not a separate version of gradient descent.

*Source: PDF question 76.*

</details>

### H30. How can you reduce the vanishing gradient problem? [Conceptual]

<details><summary>Answer</summary>

Use activations such as ReLU or its variants instead of saturating sigmoid or tanh layers, and initialise weights appropriately with Xavier or He initialisation. Add residual connections so gradients have shorter paths, and use batch or layer normalisation. For recurrent networks, gated architectures such as LSTMs and GRUs preserve information over longer sequences. Transformers also shorten the path between distant positions through attention. Gradient clipping mainly addresses **exploding** gradients, not vanishing ones.

*Source: PDF question 77.*

</details>

### H31. What is a Bayesian network? [Conceptual]

<details><summary>Answer</summary>

A Bayesian network is a directed acyclic graph whose nodes are random variables and whose edges represent direct dependencies. Each node has a conditional probability distribution given its parents, and the joint distribution factors as $P(X_1,\ldots,X_n)=\prod_i P(X_i \mid \text{parents}(X_i))$. Given some observed evidence, inference computes probabilities of other variables, for example the probability of a disease given symptoms. The arrows encode probabilistic dependencies; interpreting them as causal requires additional assumptions. Naive Bayes is a special case in which the class points to each feature.

*Source: PDF question 86.*

</details>

### H32. What are the two components of a Bayesian logic program? [Conceptual]

<details><summary>Answer</summary>

A Bayesian logic program combines logic programming with Bayesian networks. The **qualitative** component is a set of Bayesian clauses that describes relationships between entities and determines the structure of the resulting graph. The **quantitative** component consists of conditional probability distributions attached to those clauses. Together they generate a Bayesian network for a particular set of objects, which allows reasoning about relations without writing a separate network for every object.

*Source: PDF question 87.*

</details>

## Sequence learning

### H33. What is sequence prediction? [Conceptual]

<details><summary>Answer</summary>

Sequence prediction uses ordered observations to predict the next element or a future sequence. Examples are predicting the next word, the next purchase, tomorrow's demand or the next page a user visits. Models range from Markov models and n-grams to recurrent networks and transformers. Split training and test data by time so that future observations do not leak into training.

*Source: PDF question 95.*

</details>

### H34. Which methods are used for sequential supervised learning? [Conceptual]

<details><summary>Answer</summary>

**Sliding-window** methods turn a fixed window of past observations into features for an ordinary classifier; recurrent sliding windows also feed previous predictions back as features. **Hidden Markov models** are generative models of hidden states and observations. **Maximum-entropy Markov models** and **conditional random fields** are discriminative; CRFs model the whole label sequence jointly and avoid the label-bias problem of locally normalised models. Graph transformer networks learn compositions of transducers. Modern alternatives include RNNs, LSTMs and transformers.

See [20 time series basics](../notes/20-time-series-basics-for-ml.md).

*Source: PDF question 91.*

</details>

### H35. Where do sequential prediction problems arise in robotics and information processing? [Conceptual]

<details><summary>Answer</summary>

In robotics, examples include tracking a robot's position from sensor readings, predicting the motion of nearby people or objects, choosing a sequence of control actions, and learning from demonstrations. In information processing, examples include speech recognition, part-of-speech tagging, handwriting recognition, machine translation, next-word prediction and sensor or network monitoring. They are often grouped into structured prediction, imitation learning and model-based reinforcement learning.

*Source: PDF question 93.*

</details>

### H36. What are the main categories of sequence learning? [Conceptual]

<details><summary>Answer</summary>

- **Sequence recognition:** assign a label to a whole sequence, such as deciding whether a review is positive.
- **Sequence prediction:** predict the next element or a sequence of labels, such as forecasting demand or tagging words.
- **Sequence generation:** produce a new sequence, such as synthesising music or translating a sentence.
- **Sequential decision making:** choose actions over time based on the current state, such as a robot navigating or an agent in reinforcement learning.

The categories overlap; for example, translation can be viewed as conditional sequence generation.

*Source: PDF question 94.*

</details>

## Promoted from the coverage map

These two source questions were previously listed as already covered, but the linked answers only touched a related topic. They are answered here.

### H37. What are some business applications of supervised learning? [Conceptual]

<details><summary>Answer</summary>

Supervised learning is used when past examples have labels. Common business uses include credit-risk scoring and fraud detection, email spam filtering, customer-churn prediction, demand or price forecasting, diagnosis support, and sentiment classification of reviews or tickets. Classification predicts a category, such as fraud or not fraud; regression predicts a number, such as next month's demand. A good answer names the label and the decision the prediction supports.

*Source: PDF question 60.*

</details>

### H38. What is a classifier in machine learning? [Conceptual]

<details><summary>Answer</summary>

A classifier is a supervised model that assigns an input to one of a fixed set of classes, or to several classes in a multi-label problem. It learns from labelled examples and predicts the class of a new example, often by turning a score or probability into a label with a threshold. Examples are logistic regression, naive Bayes, KNN, SVMs, decision trees and neural networks. An email filter that labels a message as spam or not spam is a classifier.

*Source: PDF question 81.*

</details>

## Already covered elsewhere

These 59 source questions link to existing answers. The final three rows are repeats within the source itself.

| PDF # | Topic | Answer | Note on the source |
|---|---|---|---|
| 3 | Kernel trick in SVM | [I10. What is a kernel in SVM?](codebasics_interview_qa_answers.md#i10-what-is-a-kernel-in-svm) | — |
| 4 | Cross-validation techniques | [M25. Cross-validation variants — when do you use each?](ml_interview_qa_advanced.md#validation-tuning-and-metrics); [types of cross-validation](../notes/12-metrics-and-validation.md#from-the-reference-course-types-of-cross-validation) | M25 does not name the holdout method. The metrics note lists holdout, K-fold, leave-one-out, stratified K-fold and time-series CV. Leave-p-out leaves out $p$ rows; leave-one-out is the case $p=1$. |
| 5 | Bagging vs boosting | [master index: 18. Bagging vs boosting](../INTERVIEW_QA_MASTER_INDEX.md#18-bagging-vs-boosting-conceptual) | The source's distinction is oversimplified: boosting usually combines the same type of learner (often trees), mainly reduces bias but can also affect variance, and bagging mainly reduces variance. |
| 6 | SVM kernels | [I10. What is a kernel in SVM?](codebasics_interview_qa_answers.md#i10-what-is-a-kernel-in-svm) | — |
| 7 | Out-of-bag error | [book: What is out-of-bag error, and why is it nearly free?](book_ml_questions.md#ch-6-statistical-machine-learning) | The source abbreviates out-of-bag as "OBB"; the standard abbreviation is **OOB**. |
| 8 | K-means vs KNN | [P4. How is KNN different from K-means?](interview_qa_2020_pdf.md#p4-how-is-knn-different-from-k-means) | The source claims KNN always performs better than K-means; they solve different tasks. |
| 9 | Variance inflation factor | [master index: 31. Multicollinearity and VIF](../INTERVIEW_QA_MASTER_INDEX.md#31-multicollinearity-and-vif-numerical) | — |
| 10 | Support vector machines | [B12. Purpose of SVM](codebasics_interview_qa_answers.md#b12-purpose-of-svm) | — |
| 11 | Supervised vs unsupervised learning | [B2. Supervised vs unsupervised learning](codebasics_interview_qa_answers.md#b2-supervised-vs-unsupervised-learning) | — |
| 12 | Precision and recall | [master index: 13. Precision, recall and F1](../INTERVIEW_QA_MASTER_INDEX.md#13-precision-recall-and-f1-numerical) | The source repeats the precision formula for recall. Recall is $TP/(TP+FN)$. |
| 13 | L1 vs L2 regularisation | [master index: 6. L1 vs L2 regularisation](../INTERVIEW_QA_MASTER_INDEX.md#6-l1-vs-l2-regularisation-conceptual) | The source says ridge uses L1. Ridge uses **L2**; lasso uses L1. |
| 15 | F1 score | [master index: 13. Precision, recall and F1](../INTERVIEW_QA_MASTER_INDEX.md#13-precision-recall-and-f1-numerical) | — |
| 16 | Type I and type II errors | [round 2: What are type 1 and type 2 errors, and what is power?](book_ml_questions_round2.md#sampling-leakage-and-experiments) | — |
| 17 | ROC curve | [ROC curve and AUC](../notes/codebasics/model-evaluation-fine-tuning.md#roc-curve--auc); [P42. What is the relationship between true positive rate and recall?](interview_qa_2020_pdf.md#p42-what-is-the-relationship-between-true-positive-rate-and-recall) | The earlier links named the axes but did not explain that the curve is traced by moving the classification threshold. |
| 21 | Selecting important variables | [M22. Filter, wrapper and embedded feature selection?](ml_interview_qa_advanced.md#dimensionality-reduction-and-feature-selection) | — |
| 23 | Overfitting | [master index: 2. Overfitting vs underfitting: how do you tell?](../INTERVIEW_QA_MASTER_INDEX.md#2-overfitting-vs-underfitting-how-do-you-tell-conceptual) | — |
| 24 | Standard deviation and variance | [ST2. Standard deviation vs variance vs standard error?](statistics_interview_qa.md#descriptive-statistics-and-distributions); [master index: 1. Bias–variance tradeoff](../INTERVIEW_QA_MASTER_INDEX.md#1-biasvariance-tradeoff-conceptual) | The source uses "variance" for model variance, the sensitivity of a fitted model to the training sample, as well as for spread of the data. ST2 covers the statistical spread; the bias–variance answer covers model variance. |
| 26 | Bias | [B6. What is bias?](codebasics_interview_qa_answers.md#b6-what-is-bias); [ST13. What are common sampling biases?](statistics_interview_qa.md#sampling-estimation-and-confidence-intervals) | — |
| 27 | Types of machine learning | [B1. What is Machine Learning?](codebasics_interview_qa_answers.md#b1-what-is-machine-learning) | — |
| 28 | Classification vs regression | [B3. Classification vs regression](codebasics_interview_qa_answers.md#b3-classification-vs-regression) | — |
| 29 | Confusion matrix | [B10. Purpose of a confusion matrix](codebasics_interview_qa_answers.md#b10-purpose-of-a-confusion-matrix) | — |
| 30 | Handling high variance | [master index: 2. Overfitting vs underfitting: how do you tell?](../INTERVIEW_QA_MASTER_INDEX.md#2-overfitting-vs-underfitting-how-do-you-tell-conceptual) | — |
| 32 | Corrupted or missing values | [M1. What are MCAR, MAR and MNAR?](ml_interview_qa_advanced.md#data-preparation-and-leakage); [M2. Mean imputation vs median vs model-based imputation?](ml_interview_qa_advanced.md#data-preparation-and-leakage); [M3. Why add a missing-indicator column?](ml_interview_qa_advanced.md#data-preparation-and-leakage) | — |
| 35 | Entropy vs information gain | [entropy and information gain](../notes/08-decision-trees.md#entropy-and-information-gain); [master index: 20. Gini vs entropy](../INTERVIEW_QA_MASTER_INDEX.md#20-gini-vs-entropy-numerical) | The earlier P27 link only mentions information gain as the impurity drop. The decision-tree note defines both entropy and information gain, with a worked split. |
| 36 | SGD vs gradient descent | [P19. Batch gradient descent vs stochastic gradient descent](interview_qa_2020_pdf.md#p19-batch-gradient-descent-vs-stochastic-gradient-descent) | — |
| 37 | Gini impurity vs entropy | [master index: 20. Gini vs entropy](../INTERVIEW_QA_MASTER_INDEX.md#20-gini-vs-entropy-numerical) | In the source table, Gini is described as more complex than entropy; Gini is actually cheaper because it has no logarithm. Gini is the chance that two labels drawn independently from the node's class distribution disagree, and the stated ranges apply to binary classification. |
| 39 | Ensemble learning | [A2. Overfitting decision tree; ensembles and feature importance](codebasics_interview_qa_answers.md#a2-overfitting-decision-tree-ensembles-and-feature-importance); [master index: 18. Bagging vs boosting](../INTERVIEW_QA_MASTER_INDEX.md#18-bagging-vs-boosting-conceptual) | — |
| 40 | Collinearity and multicollinearity | [master index: 31. Multicollinearity and VIF](../INTERVIEW_QA_MASTER_INDEX.md#31-multicollinearity-and-vif-numerical) | The linked answer explains multicollinearity and its effect on coefficients, but does not separate the two words. Collinearity usually means a strong linear relationship between two predictors; multicollinearity means one predictor is nearly a linear combination of several others. In interviews the terms are often used interchangeably. |
| 41 | Random forest vs gradient boosting | [module bank: Random Forest vs Gradient Boosting?](questions.md#09-ensembles) | — |
| 43 | Association rule mining | [P32. What is association rule mining?](interview_qa_2020_pdf.md#p32-what-is-association-rule-mining) | — |
| 44 | A/B testing | [ST29. How do you design an A/B test?](statistics_interview_qa.md#ab-testing-and-experiments) | — |
| 46 | Cluster sampling | [ST12. Simple random vs stratified vs cluster sampling?](statistics_interview_qa.md#sampling-estimation-and-confidence-intervals) | — |
| 47 | Curse of dimensionality | [M19. What is the curse of dimensionality?](ml_interview_qa_advanced.md#dimensionality-reduction-and-feature-selection) | — |
| 49 | Outliers | [P13. How do you treat outliers?](interview_qa_2020_pdf.md#p13-how-do-you-treat-outliers) | — |
| 51 | Linear regression assumptions | [master index: 9. Linear regression assumptions](../INTERVIEW_QA_MASTER_INDEX.md#9-linear-regression-assumptions-conceptual) | — |
| 52 | Variance inflation factor (repeat) | [master index: 31. Multicollinearity and VIF](../INTERVIEW_QA_MASTER_INDEX.md#31-multicollinearity-and-vif-numerical) | Repeats PDF question 9. The source's explanation of VIF is also off: $VIF_j=1/(1-R_j^2)$, comparing the coefficient variance in the full model with its variance if feature $j$ were uncorrelated with the other features. |
| 54 | Lazy learner | [round 2: Why is KNN called a lazy learner?](book_ml_questions_round2.md#knn-trees-and-ensembles) | — |
| 56 | Choosing a classifier by data size | [P25. How do you choose a classifier?](interview_qa_2020_pdf.md#p25-how-do-you-choose-a-classifier) | — |
| 57 | Training vs test set | [master index: 4. Train, validation and test sets](../INTERVIEW_QA_MASTER_INDEX.md#4-train-validation-and-test-sets-conceptual) | The train/test table in the source is garbled: the training set is the labelled data used to fit the model, and a labelled test set is used only for final evaluation. A 70/30 split is just one option. |
| 58 | False positives and false negatives | [P40. False positives and false negatives: which matters more?](interview_qa_2020_pdf.md#p40-false-positives-and-false-negatives-which-matters-more) | — |
| 59 | Semi-supervised learning | [P2. What is semi-supervised learning?](interview_qa_2020_pdf.md#p2-what-is-semi-supervised-learning) | — |
| 62 | Random forest | [module bank: Why a forest?](questions.md#09-ensembles); [book: How does a random forest differ from plain bagging?](book_ml_questions.md#ch-6-statistical-machine-learning) | A random forest does not select one "best" tree; it aggregates the predictions of all its trees. |
| 63 | Bias–variance tradeoff | [master index: 1. Bias–variance tradeoff](../INTERVIEW_QA_MASTER_INDEX.md#1-biasvariance-tradeoff-conceptual) | — |
| 64 | Decision tree pruning | [P28. What is pruning, and how is it done?](interview_qa_2020_pdf.md#p28-what-is-pruning-and-how-is-it-done) | — |
| 65 | Reduced-error pruning | [P28. What is pruning, and how is it done?](interview_qa_2020_pdf.md#p28-what-is-pruning-and-how-is-it-done) | The source says a subtree is removed if the resulting tree performs worse. Reduced-error pruning keeps a prune only if **validation** error does not increase. |
| 66 | Decision tree classification | [P27. What are the steps in building a decision tree?](interview_qa_2020_pdf.md#p27-what-are-the-steps-in-building-a-decision-tree) | — |
| 67 | Logistic regression | [master index: 12. Logistic regression: why log loss, and how are coefficients read?](../INTERVIEW_QA_MASTER_INDEX.md#12-logistic-regression-why-log-loss-and-how-are-coefficients-read-conceptual) | Logistic regression outputs a probability; 0.5 is only a default threshold and should be tuned to the costs of errors. |
| 68 | Dimensionality reduction methods | [P31. What are unsupervised learning techniques?](interview_qa_2020_pdf.md#p31-what-are-unsupervised-learning-techniques); [M20. PCA vs t-SNE vs UMAP?](ml_interview_qa_advanced.md#dimensionality-reduction-and-feature-selection); [M22. Filter, wrapper and embedded feature selection?](ml_interview_qa_advanced.md#dimensionality-reduction-and-feature-selection) | The source also lists combining features and removing collinear features, which are feature selection or feature engineering rather than only projection methods. M22 covers dropping redundant features. |
| 69 | Recommendation system | [P34. What is a recommender system?](interview_qa_2020_pdf.md#p34-what-is-a-recommender-system) | — |
| 70 | K-nearest neighbours | [master index: 22. KNN: choosing K and why scaling matters](../INTERVIEW_QA_MASTER_INDEX.md#22-knn-choosing-k-and-why-scaling-matters-conceptual); [P4. How is KNN different from K-means?](interview_qa_2020_pdf.md#p4-how-is-knn-different-from-k-means) | — |
| 71 | Choosing an algorithm for a dataset | [P25. How do you choose a classifier?](interview_qa_2020_pdf.md#p25-how-do-you-choose-a-classifier) | — |
| 72 | Email spam filter | [P26. How would you design an email spam filter?](interview_qa_2020_pdf.md#p26-how-would-you-design-an-email-spam-filter) | — |
| 73 | Avoiding overfitting | [master index: 2. Overfitting vs underfitting: how do you tell?](../INTERVIEW_QA_MASTER_INDEX.md#2-overfitting-vs-underfitting-how-do-you-tell-conceptual); [common causes and fixes](../notes/overfitting-underfitting.md#common-causes-and-fixes) | The master-index answer is mainly about diagnosis, although it lists variance fixes. The overfitting note lists regularisation, more data, early stopping, pruning and ensembles. |
| 74 | Selection bias | [ST13. What are common sampling biases?](statistics_interview_qa.md#sampling-estimation-and-confidence-intervals) | — |
| 75 | Types of supervised learning | [B3. Classification vs regression](codebasics_interview_qa_answers.md#b3-classification-vs-regression) | — |
| 78 | Data mining vs machine learning | [P6. What is the difference between data mining and machine learning?](interview_qa_2020_pdf.md#p6-what-is-the-difference-between-data-mining-and-machine-learning) | — |
| 80 | Uses of unsupervised learning | [P31. What are unsupervised learning techniques?](interview_qa_2020_pdf.md#p31-what-are-unsupervised-learning-techniques) | — |
| 85 | Isotonic regression | [M10. Platt scaling vs isotonic regression?](ml_interview_qa_advanced.md#algorithms-in-depth) | — |
| 98 | Stages of building a model | [B4. What are the ML project steps?](codebasics_interview_qa_answers.md#b4-what-are-the-ml-project-steps) | — |
| 18 | Deep learning vs machine learning | [H1](#h1-how-are-artificial-intelligence-machine-learning-and-deep-learning-related-conceptual) | Overlaps PDF question 1. |
| 20 | Artificial intelligence | [H1](#h1-how-are-artificial-intelligence-machine-learning-and-deep-learning-related-conceptual) | Overlaps PDF question 1. |
| 61 | Inductive vs deductive ML (repeat) | [H4](#h4-what-is-the-difference-between-inductive-and-deductive-reasoning-in-machine-learning-conceptual) | Overlaps PDF question 31. |

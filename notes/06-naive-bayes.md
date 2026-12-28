# Naive Bayes

Source: codebasics Titanic Gaussian NB exercise + core concepts.  
**Industrial relevance added:** when it is (and is not) used in production, plus practical pitfalls.

## What it is

Bayes rule plus a strong assumption: features are independent given the class.

$$
P(y \mid x) \propto P(y) \prod_j P(x_j \mid y)
$$

The assumption is false for almost every real table. The classifier still works when the dependence is mild, especially on text, because only the ranking of classes matters.

## Variants

- **Gaussian**: continuous features, each class has its own mean and variance per column. Used on the Titanic exercise.
- **Multinomial**: counts, such as word frequencies. The classic text baseline.
- **Bernoulli**: binary flags, word present or absent.
- **Categorical**: discrete levels that are not counts.

Zero probability kills the product. Laplace smoothing adds a fake count so an unseen word does not zero the whole class.

### Practical code (Titanic – Gaussian NB)

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix

df = pd.read_csv("titanic.csv")
# Drop low-value columns, handle missing, encode categoricals (simplified)
df = df.drop(columns=["passenger_id", "name", "sib_sp", "parch", "ticket", "cabin", "embarked"], errors="ignore")
df = df.dropna()

# Example encoding
for col in ["sex", "p_class"]:
    if col in df.columns:
        df[col] = LabelEncoder().fit_transform(df[col])

X = df.drop("survived", axis=1)
y = df["survived"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

model = GaussianNB()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print(classification_report(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))
```

## Industrial relevance

- Extremely fast to train and predict; still a strong baseline for text classification (spam, intent, document categorization).
- Rarely the final model on tabular data today (gradient boosting usually wins), but useful when you need probabilistic outputs quickly or have very little data.
- Gaussian NB assumes normality per feature per class — check distributions or transform skewed features (e.g., log income) before using it.
- In production pipelines it is sometimes kept as a lightweight fallback or for online learning scenarios.

## From the book: Practical Statistics for Data Scientists, ch. 5

Book summary: [ch. 5 note](../docs/book_notes/practical_statistics_for_data_scientists/ch5-classification.md).

- **Why "naive" is needed:** exact Bayes would need training rows that match the new record on every predictor, and with more than a few predictors there are none.
- **Numeric predictors:** bin them into categories, or model each with a per-class normal distribution.
- **Probabilities are biased, rankings are useful.** The book uses naive Bayes for ranking, not for calibrated probabilities. [`code/05`](../code/05_naive_bayes_and_lda.py) computes the posterior by hand and with CategoricalNB and compares it with the exact rate in the data.
- Related: [15 discriminant analysis](15-discriminant-analysis.md). Math: [ML_MATH §10](../docs/ML_MATH.md#10-naive-bayes-and-discriminant-analysis).
- **Round 2:** an eight-row naive Bayes calculation with Laplace smoothing: [worked example 5](../docs/WORKED_EXAMPLES.md#5-naive-bayes-with-laplace-smoothing).

## From the reference course: intuition and variants

Source: `1.0-Naive+Bayes+Classifier+Indepth+Intuition.pdf`, `2.0-Variants+of+Naive+Bayes+.pdf` and `3.0-Naive+Bayes+Implementation.ipynb`.

The course builds the classifier from Bayes' theorem:

$$
P(y \mid x_1, \dots, x_p) = \frac{P(y)\, P(x_1, \dots, x_p \mid y)}{P(x_1, \dots, x_p)}
$$

The denominator is the same for every class, so the predicted class is the one with the largest $P(y)\prod_j P(x_j \mid y)$. The "naive" step replaces the joint likelihood $P(x_1, \dots, x_p \mid y)$ by the product of the separate likelihoods.

How each $P(x_j \mid y)$ is estimated depends on the feature type, which is what separates the variants:

| Variant | Feature type | How the likelihood is estimated |
|---|---|---|
| Gaussian | Continuous | Normal density with the class mean and variance of that feature |
| Multinomial | Counts | Relative frequency of each count level, e.g. word counts |
| Bernoulli | Binary | Probability the feature is 1, e.g. word present or absent |
| Categorical | Discrete categories | Frequency of each category in the class |

- Work in log space for many features: the product of many small probabilities underflows, and a sum of logs does not.
- Naive Bayes trains in one pass over the data, so it is a fast baseline and works with little data.
- The probabilities it returns are often pushed toward 0 or 1, so use them for ranking rather than as calibrated risks.

## Diagram: Naive Bayes prediction

```mermaid
flowchart LR
    X["Input features"] --> L1["Likelihood per feature given class A"]
    X --> L2["Likelihood per feature given class B"]
    PA["Prior P(A)"] --> SA["Score A = prior x product of likelihoods"]
    PB["Prior P(B)"] --> SB["Score B = prior x product of likelihoods"]
    L1 --> SA
    L2 --> SB
    SA --> CMP{"Which score is larger?"}
    SB --> CMP
    CMP --> OUT["Predicted class"]
    SM["Laplace smoothing avoids zero likelihoods"] -.-> L1
```

## Interview questions

1. Why is it called “naive”? The conditional independence assumption.
2. Why does Naive Bayes still work well on text even though words are not independent?
3. What is Laplace smoothing and why is it necessary?
4. When would Gaussian NB perform poorly? (Skewed features, strong feature dependence, multimodal distributions.)
5. Compare Multinomial NB vs Gaussian NB. When would you use each?
6. How does Naive Bayes handle missing values or continuous features?
7. Walk through training a Gaussian NB model on a tabular dataset with sklearn and evaluating it with a classification report.

# Support vector machines

Source: codebasics weather classification exercise (linear vs RBF) + core concepts.  
**Exercise notebook:** [svm_weather_classification.ipynb](07-svm/svm_weather_classification.ipynb)

## Hyperplane

In d dimensions a hyperplane is defined by

$$
w \cdot x + b = 0
$$

The signed distance from a point to the plane is proportional to $w \cdot x + b$. SVM looks for the plane that maximizes the margin between the two classes.

## Classifier

Find the hyperplane with the widest margin. Points on the margin (or inside it when soft-margin) are the support vectors. The other points do not define the boundary.

Hard margin requires perfect separation. Soft margin allows violations, controlled by `C`.  
- Large `C` → fewer violations, can overfit.  
- Small `C` → wider, simpler margin.

## Kernels

A kernel is a similarity. It lets the boundary curve without you building the extra features.

- **Linear**: same family as logistic regression, different loss. Fast and interpretable.
- **Polynomial**: curved boundary. Degree is a hyperparameter. Degree 2 or 3 is common; higher degrees overfit quickly.
- **RBF (Gaussian)**: local similarity. The default when you do not know the shape. `gamma` sets how far a point’s influence reaches. Large gamma → each point only affects a tiny neighborhood → overfit. Small gamma → almost linear.

**Always scale features.** SVM margins are geometric; unscaled features distort the geometry.

### Practical code (weather classification – linear vs RBF)

```python
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# Assume df is loaded and preprocessed (one-hot + scale done, or use pipeline)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Linear kernel
svm_linear = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(kernel="linear"))
])
svm_linear.fit(X_train, y_train)
print("Linear accuracy:", svm_linear.score(X_test, y_test))
print(classification_report(y_test, svm_linear.predict(X_test)))

# RBF kernel with custom hyperparameters
svm_rbf = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(kernel="rbf", C=0.5, gamma="auto"))
])
svm_rbf.fit(X_train, y_train)
print("RBF accuracy:", svm_rbf.score(X_test, y_test))
print(classification_report(y_test, svm_rbf.predict(X_test)))
```

## SVR

Regression with an epsilon-tube. Errors inside the tube are ignored. Same kernel story.

## Probabilities

SVM does not output probabilities by default. sklearn can fit a Platt scaling step (`probability=True`), but it is a separate calibration and adds cost. Logistic regression gives probabilities more naturally.

## From the reference course: margins, SVR and kernels

Source: `6-Support+Vector+Classifier.pdf`, `6.1-SVR.pdf`, `6.2-SVM+Kernels.pdf`, `2.3-+Equation+Of+a+straight+Line,Hyperplane.pdf`, and the SVC, SVR and kernels notebooks.

### Functional and geometric margin

For a point $(x_i, y_i)$ with $y_i \in \{-1, +1\}$:

- **Functional margin:** $y_i (w \cdot x_i + b)$. Positive when the point is on the correct side. It can be made bigger just by scaling $w$ and $b$, so it is not a real distance.
- **Geometric margin:** the functional margin divided by $\|w\|$. This is the actual distance from the point to the hyperplane.

The hard-margin problem asks for the largest geometric margin, which is the same as minimising $\tfrac{1}{2}\|w\|^2$ while every point has functional margin at least 1. The margin width is then $2 / \|w\|$.

**Worked example (4 points).** Positive: $(2, 2)$, $(3, 3)$. Negative: $(-2, -2)$, $(-3, -1)$. A linear SVC gives $w \approx (0.25, 0.25)$, $b \approx 0$:

| point | label | functional margin | geometric margin |
|---|---|---|---|
| (2, 2) | +1 | 1.000 | 2.829 |
| (3, 3) | +1 | 1.500 | 4.243 |
| (−2, −2) | −1 | 1.000 | 2.828 |
| (−3, −1) | −1 | 1.000 | 2.829 |

Three points sit exactly on the margin (functional margin 1): they are the support vectors. The margin width is $2/\|w\| \approx 5.658$, which equals the distance between $(2, 2)$ and $(-2, -2)$. Checked in [`code/21`](../code/21_krish_reference_worked_examples.py), section 8.

### Soft margin and hinge loss

Real data is rarely separable. The soft-margin SVM lets points cross the margin, and charges for it:

$$
\min_{w, b} \; \frac{1}{2}\|w\|^2 + C \sum_{i=1}^{m} \max\bigl(0,\; 1 - y_i (w \cdot x_i + b)\bigr)
$$

The second term is the **hinge loss**: zero for points on the correct side of the margin, growing linearly for points that violate it. $C$ trades margin width against violations.

### SVR: the epsilon tube

SVR turns the idea around. It fits a tube of half-width $\varepsilon$ around the prediction and ignores errors inside the tube. Only points outside the tube (or on its edge) are support vectors and pull the fit.

$$
L_\varepsilon(y, \hat{y}) = \max\bigl(0,\; |y - \hat{y}| - \varepsilon\bigr)
$$

- Larger $\varepsilon$: wider tube, fewer support vectors, smoother and possibly underfit.
- Larger $C$: penalises points outside the tube more, fits the training data more closely.

The SVR notebook (tips data) tunes with this grid:

```python
param_grid = {'C': [0.1, 1, 10, 100, 1000],
              'gamma': [1, 0.1, 0.01, 0.001, 0.0001],
              'kernel': ['rbf']}
grid = GridSearchCV(SVR(), param_grid, refit=True, verbose=3)   # 25 candidates x 5 folds
```

The default `GridSearchCV` score for a regressor is $R^2$.

### Kernels

A kernel computes the dot product in a higher-dimensional space without building the new features. The kernels notebook shows concentric circles that are not linearly separable in 2-D becoming separable after a transform, and compares four kernels in sklearn:

| Kernel | sklearn value | Boundary | Main extra parameters |
|---|---|---|---|
| Linear | `'linear'` | straight | `C` |
| Polynomial | `'poly'` | curved, set by degree | `C`, `degree`, `coef0` |
| RBF (Gaussian) | `'rbf'` | smooth, local | `C`, `gamma` |
| Sigmoid | `'sigmoid'` | similar to a neural-net activation; often weaker | `C`, `gamma`, `coef0` |

The SVC notebook fits each kernel, then grid-searches `C` in `[0.1, 1, 10, 100, 1000]` with the RBF kernel (`cv=5`).

**Key formulas.**

- Kernel as an inner product in a mapped space: $K(a, b) = \phi(a)^\top \phi(b)$.
- Linear: $K(a, b) = a^\top b$. Polynomial: $K(a, b) = (\gamma\, a^\top b + c)^d$.
- RBF: $K(a, b) = \exp\!\left(-\gamma\,\lVert a - b\rVert^2\right)$; large $\gamma$ means a narrow, local influence.
- Dual form: $\max_\alpha \sum_i \alpha_i - \tfrac{1}{2}\sum_{i,j}\alpha_i\alpha_j y_i y_j K(x_i, x_j)$ with $0 \le \alpha_i \le C$; only support vectors have $\alpha_i > 0$.
- Decision function: $f(x) = \sum_i \alpha_i y_i K(x_i, x) + b$.

See also: [ML_MATH §14](../docs/ML_MATH.md#14-svm-margins-and-kernels), [deep learning math notes](https://github.com/yash9614/lear_deepintodl/blob/main/docs/DL_MATH.md).

## Diagram: SVM margin and kernel trick

```mermaid
flowchart TD
    A["Training points of two classes"] --> B{"Linearly separable in original space?"}
    B -- yes --> C["Linear SVM: maximise margin 2 / ||w||"]
    B -- no --> D["Kernel trick: implicit map to higher dimension"]
    D --> E["RBF or polynomial kernel"]
    E --> F["Linear separator in mapped space = curved boundary in original space"]
    C --> G["Support vectors: points on or inside the margin"]
    F --> G
    H["C controls margin violations; gamma controls RBF locality"] -.-> G
```

## Interview questions

1. SVM vs logistic regression? Both can draw a linear boundary. SVM optimizes the margin. Logistic optimizes likelihood. Logistic gives probabilities more naturally. SVM needs a separate calibration step.
2. What is a support vector? A training point on or inside the margin. Delete a non-support point and the hard-margin boundary stays the same.
3. Explain the effect of `C` and `gamma` in an RBF SVM.
4. Why must you scale features before training an SVM?
5. When would you prefer a linear kernel over RBF?
6. How does the kernel trick work at a high level?
7. Walk through building an sklearn Pipeline that scales data and trains an RBF SVM.
8. What are the practical drawbacks of SVM on large datasets?

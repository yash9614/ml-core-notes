# End-to-End ML Projects: Structure, Tracking and Deployment

**Run it:** [`code/24`](../code/24_feature_engineering_pipeline.py) shows the leakage-free `Pipeline` + `ColumnTransformer` preprocessing that a project module should wrap.

Source: the two end-to-end projects in the reference repo, `ML/mlproject-main` (student exam-score regression, Flask) and `ML/NETWORKsecurity` (phishing / network-security classification, FastAPI), plus `mlflow_dagshub.txt`. The high-level lifecycle is in [ML project lifecycle](codebasics/ml-project-lifecycle.md); this note is about how the reference projects are actually built.

## The shared project layout

Both projects use the same modular layout. Each stage is a class in its own file, and stages pass typed "artifact" objects (file paths) to the next stage.

```mermaid
flowchart LR
    A[Data source] --> B[Data ingestion]
    B --> C[Data validation]
    C --> D[Data transformation]
    D --> E[Model trainer]
    E --> F[Saved model + preprocessor]
    F --> G[Prediction pipeline]
    G --> H[Web app or API]
```

| Part | Role |
|---|---|
| `components/` | one file per stage: ingestion, (validation), transformation, model trainer |
| `pipeline/` | `training_pipeline` chains the stages; `predict_pipeline` loads the saved objects and predicts |
| `entity/` or config dataclasses | configuration (paths) and artifacts (outputs) of each stage |
| `exception.py`, `logger.py` | one custom exception type and one logger, used by every stage |
| `utils.py` | `save_object` / `load_object` (pickle or dill), `evaluate_models` |
| `artifacts/` | files written by each run: raw data, train/test splits, the fitted preprocessor, the model |
| `app.py`, `templates/` | the web layer |
| `setup.py`, `requirements.txt` | makes the project installable as a package (`-e .` in requirements) |

Saving the **preprocessor together with the model** matters: at prediction time the new row must get exactly the same encoding and scaling as the training rows. `PredictPipeline` loads both files and calls `preprocessor.transform` before `model.predict`.

## Project 1: student performance (regression, Flask)

- **Task:** predict a student's math score from gender, ethnicity group, parental education, lunch, test preparation, reading and writing scores.
- **Start in notebooks:** an EDA notebook, then a model-training notebook that compares nine regressors on test $R^2$.
- **Preprocessing:** a numeric pipeline (impute, `StandardScaler`) and a categorical pipeline (`OneHotEncoder`, then scaling), combined in a `ColumnTransformer`.
- **Model selection in the script:** `evaluate_models` runs `GridSearchCV` (cv = 3) for each model with its own parameter grid, refits with the best parameters, and returns the test $R^2$ of each.
- **Serving:** a Flask form collects the inputs, builds a one-row DataFrame (`CustomData`), and shows the prediction. Deployment settings for AWS Elastic Beanstalk are in `.ebextensions/`.

Test $R^2$ from the model-training notebook:

| Model | test $R^2$ |
|---|---|
| Ridge | 0.881 |
| Linear Regression | 0.880 |
| CatBoost | 0.852 |
| AdaBoost | 0.850 |
| Random Forest | 0.847 |
| Lasso | 0.825 |
| XGBoost | 0.822 |
| KNN | 0.784 |
| Decision Tree | 0.760 |

The lesson: on data where the target is close to a linear combination of the inputs (reading and writing scores), plain linear models beat the ensembles. Always include the simple baseline in the comparison. The notebook then shows an actual / predicted / difference table for error analysis.

Parameter grids used by the trainer:

```python
params = {
    "Decision Tree": {"criterion": ["squared_error", "friedman_mse", "absolute_error", "poisson"]},
    "Random Forest": {"n_estimators": [8, 16, 32, 64, 128, 256]},
    "Gradient Boosting": {"learning_rate": [.1, .01, .05, .001],
                          "subsample": [0.6, 0.7, 0.75, 0.8, 0.85, 0.9],
                          "n_estimators": [8, 16, 32, 64, 128, 256]},
    "Linear Regression": {},
    "XGBRegressor": {"learning_rate": [.1, .01, .05, .001], "n_estimators": [8, 16, 32, 64, 128, 256]},
    "CatBoosting Regressor": {"depth": [6, 8, 10], "learning_rate": [0.01, 0.05, 0.1], "iterations": [30, 50, 100]},
    "AdaBoost Regressor": {"learning_rate": [.1, .01, 0.5, .001]},
}
```

## Project 2: network security (classification, FastAPI, tracking)

This project adds the production pieces the first one lacks.

| Stage | What it does |
|---|---|
| Push data | loads the CSV into MongoDB (`push_data.py`) |
| Data ingestion | reads the collection from MongoDB, writes it to a feature store, splits train / test |
| Data validation | checks the number of columns against `data_schema/schema.yaml`, then runs a **drift check** |
| Data transformation | a pipeline whose first step is `KNNImputer`; the fitted object is saved |
| Model trainer | compares classifiers with `GridSearchCV`, picks the best, logs to MLflow |
| Sync | copies the artifacts and the final model to an S3 bucket, one folder per timestamp |

**Drift check.** For each column, a two-sample Kolmogorov–Smirnov test compares the training data with the new data. If the p-value is at least 0.05 the column is treated as coming from the same distribution; below 0.05 it is flagged as drifted. The results go to a YAML drift report. With many columns, some will be flagged by chance, so treat the report as a signal to investigate, not an automatic failure.

**Model comparison.** Random Forest, Decision Tree, Gradient Boosting, Logistic Regression and AdaBoost, each with a small grid (for example `criterion` in `gini`, `entropy`, `log_loss` for the tree; `n_estimators` and `learning_rate` for the boosting models). The best model is chosen by the highest score in the report.

**Experiment tracking with MLflow.** The trainer logs F1, precision and recall for train and test, and the model, to an MLflow server (DagsHub hosts one). Tracking lets you compare runs instead of overwriting results. `mlflow_dagshub.txt` in the reference repo points to a course repo on the MLflow, DagsHub and BentoML lifecycle.

**Serving and packaging.** `app.py` is a FastAPI app with a `/train` route and a `/predict` route that accepts an uploaded CSV and returns predictions. The `Dockerfile` builds a Python 3.10 image, installs the AWS CLI and the requirements, and starts `app.py`. A GitHub Actions workflow builds and deploys the image.

## Things to check when copying this pattern

- **Save the fitted object, not the class.** A wrapper that bundles preprocessor and model must be instantiated before it is pickled.
- **Match form fields to feature names.** In the Flask app of project 1 the reading and writing score inputs are read from each other's form fields, so swapped inputs would silently swap the features. Test the web layer with known rows.
- **Keep credentials out of code.** Connection strings and tracking passwords belong in environment variables or a secret store, never in the repository.
- **Pick the model on validation or CV scores,** not on the test set, if you also report test performance.
- **Monitor after deployment:** drift reports, prediction distributions and the share of flagged rows ([lifecycle note](codebasics/ml-project-lifecycle.md#monitoring-and-mlops-feedback)).

## Interview questions

1. Why save the preprocessing object with the model? The same transformations must be applied at prediction time; refitting on new data would change encodings and scales.
2. What is an artifact in an ML pipeline? A file produced by a stage (data split, fitted preprocessor, model) and passed on by path.
3. How would you detect data drift between training and production data? Compare feature distributions, e.g. a KS test per numeric column, and track the results over time.
4. Why use MLflow or another tracking tool? To record parameters, metrics and models of each run so runs can be compared and reproduced.
5. A gradient boosting model loses to linear regression on your dataset. What does that suggest? The relationship may be mostly linear; keep the simpler model unless the gain is real on held-out data.
6. Why package a project with `setup.py`? So imports like `from src.components...` work the same locally, in CI and in the container.
7. What should never be committed to a repository? Passwords, API keys and tokens; also large data files and generated artifacts, unless intended.

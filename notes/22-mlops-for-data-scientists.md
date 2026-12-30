# MLOps for Data Scientists

Practical MLOps concepts that let a data scientist move a classical tabular model from a notebook into a monitored, reproducible system. Complements [17-end-to-end-ml-projects](17-end-to-end-ml-projects.md) (project structure, MLflow in the network-security example) and [18-production-ml-and-monitoring](18-production-ml-and-monitoring.md) (feature stores, drift types).

Source: common production gaps highlighted in industry posts (e.g. Andres Vourakis “16 MLOps concepts every data scientist should know”) and the free 5-part practical course structure at futureproofds.com/mlops. Focus is on what a data scientist needs to own, not full platform engineering.

## Why data scientists need the basics

Most models never leave the notebook. Companies increasingly want data scientists who can ship and maintain models, not only train them. The core ideas are reproducibility, packaging, tracking, automated deployment, and monitoring. You do not need Kubernetes or a full feature store on day one.

**What you can often skip early**
- Complex orchestration (Airflow/Kubeflow) until you have multiple scheduled pipelines.
- Full feature stores (Feast/Tecton) until many models share features or latency is tight.
- Advanced serving (KServe, canary at scale) until traffic justifies it.
- Heavy infrastructure-as-code until the team grows.

Start with project structure, locked environments, a simple API, experiment tracking, basic CI, and drift checks.

## 1. Project structure and reproducibility

Notebooks are for exploration. Production code lives in scripts or modules.

Typical layout (scripts-first):

```
my-ml-project/
├─ src/my_ml_project/   # importable package
├─ scripts/            # train.py, predict.py, evaluate.py
├─ notebooks/          # exploration only
├─ tests/
├─ pyproject.toml      # dependencies + project metadata
└─ uv.lock             # locked, reproducible environment (or requirements.txt + pip-tools)
```

Use `uv` (or Poetry) so the same environment is recreated on any machine or in CI. Put preprocessing and model loading in the package so the serving code imports the exact same objects used in training. See the modular layout in note 17.

## 2. Serving: FastAPI + Docker

Wrap the model in a small HTTP service so other systems can call it.

- FastAPI: define a `/predict` endpoint that accepts JSON or CSV, loads the saved preprocessor + model, transforms, and returns predictions.
- Docker: package the code, locked dependencies, and model artifact so the service runs the same on your laptop and on a server.
- Save the fitted preprocessor together with the model (as in the network-security and student projects).

Minimal mental model: the container is the unit that can be run anywhere. For classical models this is usually lightweight.

## 3. Experiment tracking and model registry (MLflow)

Log every run so you can compare and reproduce.

- Log parameters, metrics (train and validation), and the model artifact.
- Use the Model Registry to promote a version to Staging or Production without changing service code.
- The network-security project in the course dump already logs to MLflow (via DagsHub).

Tracking turns “I ran something last week” into a searchable history. The registry is the single place that says which model is currently approved.

## 4. CI/CD for ML (GitHub Actions)

Deployment is a pipeline, not a one-time action.

A basic workflow:
1. On push or on model promotion: run tests (unit + a smoke test that loads the model and predicts on a fixture).
2. Build the Docker image.
3. Push the image and deploy (or tag a new release).

Even a simple workflow that runs tests and builds the image on every commit already prevents “works on my machine” failures. The network-security project includes a GitHub Actions workflow for building and deploying.

## 5. Monitoring and drift

After deployment you need to know when performance drops.

Four practical layers (from the course structure):
- **Operational**: latency, error rate, throughput.
- **Data quality**: missing values, schema changes, unexpected ranges.
- **Data / prediction drift**: input or output distributions shift (KS test, PSI, Evidently reports).
- **Performance**: when delayed labels arrive, compare recent accuracy/AUC/business metric to the baseline.

The network-security project already does a simple KS-test drift check on new data. Evidently is a common open-source tool for generating drift reports. Alert on business metrics as well as pure model metrics. See note 18 for data vs concept vs prediction drift.

## Minimal end-to-end path for a classical model

1. Structure the project with scripts + locked environment.
2. Train, log to MLflow, save preprocessor + model.
3. Wrap in FastAPI, containerize with Docker.
4. Add a GitHub Actions workflow that tests and builds.
5. Add a scheduled or triggered drift check (even a simple script that compares recent features to training statistics).

This already covers the concepts that move most models from notebook to production and keeps them healthy.

## Interview questions

1. Why is a Jupyter notebook not a production pipeline?
2. What does a locked environment (uv.lock / poetry.lock) buy you?
3. Why save the preprocessor with the model?
4. Difference between experiment tracking and a model registry?
5. What is the smallest useful CI check for an ML project?
6. How would you detect data drift with limited infrastructure?
7. When would you introduce a feature store versus just versioning the preprocessor?
8. Name three things a data scientist should own versus what an ML platform team usually owns.

## Further reading

- Free practical course: https://futureproofds.com/resources/mlops-for-data-scientists (5 parts: structure, FastAPI+Docker, MLflow, CI/CD, monitoring with Evidently).
- Existing notes: [17](17-end-to-end-ml-projects.md), [18](18-production-ml-and-monitoring.md), [codebasics lifecycle](codebasics/ml-project-lifecycle.md).

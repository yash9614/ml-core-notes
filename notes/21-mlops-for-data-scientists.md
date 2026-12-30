# MLOps for Data Scientists

Practical concepts that take a classical ML model from a notebook to a monitored production system. Complements [17-end-to-end-ml-projects](17-end-to-end-ml-projects.md) and [18-production-ml-and-monitoring](18-production-ml-and-monitoring.md).

Inspired by practical MLOps paths for data scientists (e.g. free mini-courses that cover scripts, FastAPI, Docker, MLflow, CI/CD, and monitoring).

## Why MLOps matters for data scientists

Most of the work that makes a model useful happens after the notebook:
- Reproducible training
- Consistent serving (no training-serving skew)
- Knowing when the model is degrading
- Being able to retrain or roll back safely

You do not need to become a platform engineer. You need enough of the concepts to ship and maintain your own models.

## Core practical pieces

### 1. From notebooks to scripts
- Move training and preprocessing into versioned scripts (or modules).
- Lock dependencies (requirements.txt or better: `uv` / conda).
- Keep a clear entry point so anyone (or CI) can retrain.

### 2. Packaging and serving
- Serialize the **preprocessor + model together** (joblib / pickle / ONNX).
- Wrap prediction in a simple API (FastAPI is common and lightweight).
- Containerize with Docker so the environment is identical everywhere.

### 3. Experiment tracking and model registry
- Log parameters, metrics, and the model artifact for every run (MLflow is the usual starting point).
- Promote a model from staging to production only after it beats a baseline on a proper holdout.
- Keep the ability to roll back to a previous version.

### 4. CI/CD for ML
- On every change: run unit tests, data schema checks, and a quick model performance check.
- Build and (optionally) deploy the container automatically (GitHub Actions is enough to start).
- Never deploy a model that fails basic validation.

### 5. Monitoring
- Data drift (feature distributions shift)
- Concept drift (relationship between features and target changes)
- Prediction drift and business metrics
- Latency, errors, and throughput

Tools like Evidently, WhyLabs, or simple statistical tests (KS, PSI) are common. See the monitoring section in [18-production-ml-and-monitoring](18-production-ml-and-monitoring.md).

## Minimal starter stack (classical ML)

| Need | Simple starting point |
|---|---|
| Reproducible training | Scripts + locked dependencies |
| Experiment tracking | MLflow |
| Serving | FastAPI + Docker |
| CI | GitHub Actions |
| Monitoring | Evidently or custom drift checks |
| Feature consistency | Versioned preprocessing object (or Feast later) |

## What you can safely skip early

- Full Kubernetes orchestration (unless you already have many models or high traffic)
- Custom feature stores (pipelines + versioned preprocessors are enough at first)
- Complex model serving frameworks (FastAPI + Docker is fine for most classical models)

## Interview questions

1. What is training-serving skew and how do you prevent it?
2. Walk through how you would take a model from a notebook to a monitored API.
3. What would you log in an experiment tracking system and why?
4. How do you decide when to retrain a model in production?
5. Difference between data drift and concept drift. How would you detect each?
6. What is a model registry and why is it useful?

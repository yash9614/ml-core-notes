# Production ML, Feature Stores and Monitoring

**Run it:** [`code/19`](../code/19_calibration_rare_class_and_uplift.py) covers calibration and cost-based cutoffs used when serving scores, and [`code/24`](../code/24_feature_engineering_pipeline.py) shows reproducible preprocessing.

Classical tabular ML in production. Complements [17-end-to-end-ml-projects](17-end-to-end-ml-projects.md) and the lifecycle note.

## Feature stores

A feature store is a system that computes, stores, and serves features consistently for both training and online inference.

**Why it exists**
- Avoid training-serving skew (different code for training vs prediction).
- Reuse features across models and teams.
- Serve low-latency features for real-time prediction.

**Key ideas**
- Offline store (batch, for training) and online store (low-latency, for serving).
- Point-in-time correct joins so you do not leak future information.
- Common tools: Feast, Tecton, AWS SageMaker Feature Store, Vertex AI Feature Store.

For most small-to-medium classical ML systems you can start without a full feature store and still enforce consistency with pipelines and versioned preprocessing objects. Introduce a feature store when many models share features or latency requirements become strict.

## Model monitoring

After deployment you need to know when the model is degrading.

| Type | What to watch | Typical signals |
|---|---|---|
| Data drift | Input feature distributions change | KS test, PSI, population stability index, simple histograms |
| Concept drift | Relationship between features and target changes | Performance on recent labeled data drops |
| Prediction drift | Output distribution changes | Shift in predicted scores or class proportions |
| Operational | Latency, errors, throughput | p99 latency, error rate, throughput |

**Practical checks**
- Track feature means, variances, missing rates, and categorical frequencies over time.
- Compare recent production data to the training distribution (the drift check in the network-security project is an example).
- Keep a small labeled holdout or delayed ground truth for actual performance monitoring.
- Alert on sudden drops in key business metrics, not only model metrics.

## Serving classical models

Tree ensembles and linear models are usually cheap to serve.

- Prefer batched prediction when latency allows.
- Cache frequent predictions when the feature set is small and stable.
- Serialize the exact preprocessor + model together (joblib, pickle, ONNX, or native formats).
- For high throughput, consider optimized runtimes (ONNX Runtime, Treelite, LightGBM/XGBoost native APIs).
- Keep models small enough for the latency budget; very large ensembles can be pruned or distilled.

## Large-scale considerations

- Most classical tabular problems do not need distributed training. Spark MLlib, Dask, or Ray can help when data no longer fits on one machine.
- Feature engineering is often the bottleneck, not model training.
- Partition data by time or entity for training and validation.
- Downsample or use stratified sampling carefully when the full dataset is huge.

## Interview questions

1. What is training-serving skew and how do you prevent it?
2. When would you introduce a feature store?
3. How would you detect data drift in production?
4. Difference between data drift and concept drift?
5. How do you monitor a model when ground truth arrives with delay?
6. Why might a simple linear model be preferable to a large XGBoost model in production?

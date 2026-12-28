# Time Series Basics for Classical ML

**Run it:** [`code/24`](../code/24_feature_engineering_pipeline.py), section 3, shows `TimeSeriesSplit` folds where validation always follows training.

Most classical ML notes assume independent rows. Time series breaks that assumption. This note covers the essentials needed to avoid common mistakes.

## Key differences from tabular data

- Observations are ordered in time.
- Nearby points are usually correlated (autocorrelation).
- The future must not leak into the past during training or validation.
- Seasonality, trends, and external events matter.

## Validation (the most important part)

**Never use a random train-test split on time series.**

Correct approaches:
- **Time-based split**: train on earlier data, test on later data.
- **Rolling / expanding window**: repeatedly train up to time *t* and predict the next period.
- **Walk-forward validation**.

Leakage examples to avoid:
- Using future values as features.
- Scaling the entire dataset before splitting.
- Including the target of future periods in rolling statistics computed on the full series.

## Feature engineering for time series

Useful features that stay causal (only use past information):

- Lags: value at *t-1*, *t-7*, *t-30*, etc.
- Rolling statistics: mean, std, min, max over the last *k* periods.
- Expanding window statistics (from the beginning of the series up to *t*).
- Calendar features: day of week, month, holiday flags, hour (if applicable).
- Time since last event, number of events in the last window.
- Differences and percentage changes from previous periods.

These features can be fed into any classical model (linear regression, gradient boosting, etc.).

## Simple classical approaches

- Naive forecast (last value).
- Moving average.
- Seasonal naive (same period last cycle).
- Linear regression with trend + seasonal dummies + lags.
- Tree ensembles with lag and rolling features often work surprisingly well for many business forecasting problems.

For pure forecasting with strong seasonality or complex patterns, specialized models (ARIMA, Prophet, exponential smoothing, or modern deep learning) may outperform. The point of this note is to handle time series safely inside a classical ML workflow.

## Practical checklist

1. Sort by time.
2. Decide the forecast horizon.
3. Create features using only information available at prediction time.
4. Use a time-based or rolling validation strategy.
5. Evaluate with metrics that match the business (MAE, RMSE, MAPE, or quantile loss).
6. Check residual autocorrelation after modeling.

## Interview questions

1. Why is a random train-test split invalid for time series?
2. How would you create lag features without leakage?
3. What is walk-forward validation?
4. When would you prefer a tree model with engineered features over a pure ARIMA model?
5. How can seasonality be handled with classical ML models?
6. What is the difference between data leakage and concept drift in a forecasting setting?

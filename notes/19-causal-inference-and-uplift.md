# Causal Inference and Uplift Modeling

**Run it:** [`code/19`](../code/19_calibration_rare_class_and_uplift.py), which ends with a small T-learner uplift example.

Prediction is not the same as causation. This note covers the basics relevant to classical ML practitioners.

## Prediction vs causation

- **Prediction**: What will happen? (e.g., will this customer churn?)
- **Causation / uplift**: What would change if we intervene? (e.g., will this customer churn *less* if we send a discount?)

A model that accurately predicts churn may still recommend the wrong customers for an intervention if the people most likely to churn are also the ones least responsive to the treatment.

## Core concepts

**Potential outcomes**
For each unit there are two potential outcomes: treated and untreated. We only observe one.

**Average treatment effect (ATE)**
The average difference between treated and untreated outcomes across the population.

**Conditional average treatment effect (CATE)**
The treatment effect for a subgroup defined by features. Uplift modeling estimates CATE.

**Confounding**
A variable that affects both the treatment assignment and the outcome. Observational data is full of confounders.

## Practical approaches

### Randomized experiments (A/B tests)
The cleanest way to estimate causal effects. Random assignment removes confounding.

### Propensity score methods
Estimate the probability of receiving treatment given covariates, then use matching, weighting, or stratification to reduce confounding in observational data.

### Uplift / meta-learners
Train models that directly or indirectly estimate the difference in outcome under treatment vs control.

Common meta-learners:
- **S-learner**: one model with treatment as a feature.
- **T-learner**: separate models for treated and control groups.
- **X-learner**, **R-learner**: more advanced variants that often work better with imbalance.

### Two-model / difference approach
Fit one model on treated units and one on control units. The difference in predictions is the estimated uplift.

## When pure predictive models fail

- Targeting customers who would have converted anyway.
- Targeting customers who are likely to churn even with the treatment.
- Ignoring the cost of the intervention.

Always validate uplift models on a holdout that contains both treated and control units, and measure the incremental lift, not just predictive accuracy.

## Interview questions

1. Why is a high-accuracy churn model not enough for a retention campaign?
2. What is the difference between ATE and CATE?
3. How does random assignment help causal inference?
4. What is a propensity score and why is it useful?
5. Explain one way to estimate uplift with two models.
6. What can go wrong when you use observational data to estimate treatment effects?

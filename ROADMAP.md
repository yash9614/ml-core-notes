# ML study roadmap

## Progress checklist

Tick a stage when you can pass its self-test at the bottom of this page.

- [ ] Stage 0: Setup
- [ ] Stage 1: Data and EDA
- [ ] Stage 2: Sampling, leakage, validation
- [ ] Stage 3: Regression
- [ ] Stage 4: Classification
- [ ] Stage 5: Metrics and imbalance
- [ ] Stage 6: KNN, trees, ensembles
- [ ] Stage 7: Unsupervised
- [ ] Stage 8: Math consolidation
- [ ] Stage 9: Interview sprint
- [ ] Stage 10: Practice and projects
- [ ] Stage 11: Advanced topics (optional)

> **Feature engineering deep dive:** [notes/feature-engineering.md](notes/feature-engineering.md), with the runnable pipeline in [`code/24`](code/24_feature_engineering_pipeline.py). Read it in stage 1 and revisit it before stage 10.

Interview revision pages: [master Q&A index](INTERVIEW_QA_MASTER_INDEX.md) · [gotchas](INTERVIEW_GOTCHAS.md) · [from-scratch coding](interview_coding_from_scratch.md) · [30-minute mocks](mock_interviews_30min.md) · [glossary](GLOSSARY.md) · [visual diagrams](VISUAL_DIAGRAMS.md).

A route through this repo, built around the machine learning curriculum of *Practical Statistics for Data Scientists* (ch. 1–7) and the algorithm notes. Each stage lists what to read, what to run, what you should be able to do afterwards, and rough time for someone who already codes in Python.

```mermaid
flowchart LR
    P0[0 Setup] --> P1[1 Data and EDA]
    P1 --> P2[2 Sampling, leakage, validation]
    P2 --> P3[3 Regression]
    P3 --> P4[4 Classification]
    P4 --> P5[5 Metrics and imbalance]
    P5 --> P6[6 KNN, trees, ensembles]
    P6 --> P7[7 Unsupervised]
    P7 --> P8[8 Math consolidation]
    P8 --> P9[9 Interview sprint]
    P9 --> P10[10 Practice and projects]
    P10 --> P11[11 Advanced topics]
```

| Stage | Read | Run | You can now | Time |
|---|---|---|---|---|
| 0 Setup | [code/README](code/README.md) | install [requirements](code/requirements.txt), run script 01 | run every script in the repo | 1 h |
| 1 Data and EDA | [01 EDA for features](docs/book_notes/practical_statistics_for_data_scientists/01-eda-for-features.md), [ML landscape](notes/01-ml-landscape.md), [feature engineering](notes/feature-engineering.md) | [15](code/15_eda_for_features.py), [24](code/24_feature_engineering_pipeline.py) | choose robust summaries, spot skew and outliers, decide transforms | 3 h |
| 2 Sampling, leakage, validation | [00 foundations](docs/book_notes/practical_statistics_for_data_scientists/00-foundations-for-ml.md), [02 sampling and experiments](docs/book_notes/practical_statistics_for_data_scientists/02-sampling-leakage-and-experiments.md), [overfitting](notes/overfitting-underfitting.md) | [14](code/14_bias_variance_and_resampling.py), [16](code/16_sampling_leakage_experiments.py) | build leak-free pipelines, bootstrap a metric, run and size an A/B test | 4 h |
| 3 Regression | [02 linear regression](notes/02-linear-regression.md), [ch 4](docs/book_notes/practical_statistics_for_data_scientists/ch4-regression-and-prediction.md), [14 diagnostics](notes/14-regression-inference-and-diagnostics.md), [03 regularization](notes/03-regularization.md) | [01](code/01_linear_regression_inference.py)–[04](code/04_nonlinear_regression.py), [17](code/17_weighted_robust_factor_regression.py) | fit, interpret, diagnose and validate a regression; pick ridge, lasso or splines | 8 h |
| 4 Classification | [04 logistic](notes/04-logistic-regression.md), [06 naive Bayes](notes/06-naive-bayes.md), [15 discriminant analysis](notes/15-discriminant-analysis.md), [ch 5](docs/book_notes/practical_statistics_for_data_scientists/ch5-classification.md) | [05](code/05_naive_bayes_and_lda.py), [06](code/06_logistic_regression_glm.py) | build and explain NB, LDA and logistic models; read odds ratios | 6 h |
| 5 Metrics and imbalance | [12 metrics](notes/12-metrics-and-validation.md), [class imbalance](notes/class-imbalance.md) | [07](code/07_classification_metrics.py), [08](code/08_imbalanced_data.py), [19](code/19_calibration_rare_class_and_uplift.py) | pick metrics and cutoffs from costs, fix probabilities after resampling | 5 h |
| 6 KNN, trees, ensembles | [05 KNN](notes/05-knn.md), [08 trees](notes/08-decision-trees.md), [09 ensembles](notes/09-ensembles.md), [07 SVM](notes/07-svm.md), [ch 6](docs/book_notes/practical_statistics_for_data_scientists/ch6-statistical-machine-learning.md) | [09](code/09_knn_and_distances.py)–[11](code/11_boosting.py), [18](code/18_tree_pruning_and_boosting_details.py) | tune a forest and a boosted model; explain bagging vs boosting | 8 h |
| 7 Unsupervised | [10 clustering](notes/10-clustering.md), [11 PCA and anomalies](notes/11-anomaly-and-pca.md), [16 model-based clustering](notes/16-model-based-clustering-and-mixed-data.md), [ch 7](docs/book_notes/practical_statistics_for_data_scientists/ch7-unsupervised-learning.md) | [12](code/12_pca.py), [13](code/13_clustering.py) | reduce dimensions, cluster numeric and mixed data, choose $K$ sensibly | 5 h |
| 8 Math consolidation | [ML_MATH](docs/ML_MATH.md), [formulae](formulae.md), [worked examples](docs/WORKED_EXAMPLES.md) | [20](code/20_worked_examples.py) | derive the normal equation, log-loss gradient, PCA eigenproblem; do the examples by hand | 5 h |
| 9 Interview sprint | [master Q&A index](INTERVIEW_QA_MASTER_INDEX.md), [gotchas](INTERVIEW_GOTCHAS.md), [30-minute mocks](mock_interviews_30min.md), [from-scratch coding](interview_coding_from_scratch.md), [questions](interview/questions.md), [codebasics](interview/codebasics_questions.md), [book questions](interview/book_ml_questions.md), [round 2 questions](interview/book_ml_questions_round2.md), [coding](interview/coding_questions.md), [statistics Q&A](interview/statistics_interview_qa.md), [ML advanced Q&A](interview/ml_interview_qa_advanced.md), [case studies](interview/case_study_interview_qa.md) | answer aloud, then check | answer conceptual, maths, scenario and coding questions; use the flashcards | 6 h |
| 10 Practice | [Kaggle list](kaggle/must-try.md), [practical workflow](notes/practical-workflow.md), [17 end-to-end ML projects](notes/17-end-to-end-ml-projects.md), [pitfalls](docs/COMMON_PITFALLS.md) | one end-to-end project | apply the whole cycle on a new dataset | open-ended |
| 11 Advanced topics (optional) | [18 production ML](notes/18-production-ml-and-monitoring.md), [19 causal and uplift](notes/19-causal-inference-and-uplift.md), [20 time series](notes/20-time-series-basics-for-ml.md), [21 calibration, costs and multi-label](notes/21-calibration-cost-multilabel-classical-vs-dl.md) | apply concepts to a project | discuss feature stores, monitoring, causal effects, and time-series leakage | 3–4 h |

## Quick references while you study

- [Must-know concepts](docs/MUST_KNOW_CONCEPTS.md): 60 one-paragraph concepts
- [Algorithm comparison](docs/ML_ALGORITHM_COMPARISON.md): choosing a method
- [Glossary](docs/ML_GLOSSARY.md): terms from the book
- [Revision points](docs/book_notes/practical_statistics_for_data_scientists/revision-points.md): the book's key-ideas boxes condensed
- [Common pitfalls](docs/COMMON_PITFALLS.md): symptom → cause → fix
- [Codebasics interview Q&A, answered](interview/codebasics_interview_qa_answers.md): 34 answered questions + 12 Spot-the-Bug scenarios
- [Statistics interview Q&A](interview/statistics_interview_qa.md): 40 answered stats questions
- [ML interview Q&A, advanced round](interview/ml_interview_qa_advanced.md): 38 answered ML questions
- [Case-study interview Q&A](interview/case_study_interview_qa.md): 12 cases + Spot-the-Bug S13–S20 + portfolio review P1–P13
- [Interview Q&A from a 2020 compilation](interview/interview_qa_2020_pdf.md): 54 answered ML questions, with corrections
- [Interview Q&A from a 100-question ML compilation](interview/interview_qa_100_pdf.md): 38 new answered questions, plus links to existing answers for the rest

## Three paths

- **Two-week interview prep:** stages 1, 2 (leakage and metrics only), 5, 6, 9, plus the flashcards each day.
- **Four-week foundations:** stages 0–9 in order, one stage per weekday block, projects on weekends.
- **Maths focus:** stage 8 first, then rework stages 3, 4 and 7 with the derivations open.

## Self-test before moving on

After each stage, close the notes and:

1. Explain the idea in two sentences to an imaginary colleague.
2. Write the key formula from memory.
3. Name the main failure mode and how you would detect it.
4. Run the script and change one parameter; predict the result before looking.

## Related repositories

- [yash9614/st_aats1](https://github.com/yash9614/st_aats1): statistics foundations.
- [yash9614/lear_deepintodl](https://github.com/yash9614/lear_deepintodl): neural networks and deep learning.
- [yash9614/generative-ai-learning-path](https://github.com/yash9614/generative-ai-learning-path): applied generative AI.
- [yash9614/agentic-ai-learning-path](https://github.com/yash9614/agentic-ai-learning-path): agentic AI systems.

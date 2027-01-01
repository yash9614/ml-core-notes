# ML core notes

Study notes for the algorithms in [yash9614/Nrish_Karik_SataDience/ML](https://github.com/yash9614/Nrish_Karik_SataDience/tree/main/ML).

That folder is the raw course dump: PDFs, notebooks, and two end-to-end apps. This repo is the readable layer. Nothing here copies the slide decks.

It also follows the machine learning curriculum of *Practical Statistics for Data Scientists* (2nd ed., Bruce, Bruce and Gedeck): regression, classification, statistical ML and unsupervised learning. See [the book notes](docs/book_notes/practical_statistics_for_data_scientists/README.md).

> **Feature engineering deep dive:** [notes/feature-engineering.md](notes/feature-engineering.md) covers target encoding and smoothing (with a worked example), out-of-fold vs naive encoding, frequency encoding and rare-category grouping, interactions and polynomials, missing-value indicators, mixed-type pipelines, datetime and cyclical features, the encoding decision matrix, and scaling. Run it with [`code/24`](code/24_feature_engineering_pipeline.py).

## At a glance

| What | Where | Count |
|---|---|---|
| Topic notes | [notes/](notes/) | 22 numbered + 5 extra + 7 codebasics (34 Markdown notes) |
| Book chapter notes (Practical Statistics for Data Scientists) | [docs/book_notes/](docs/book_notes/practical_statistics_for_data_scientists/README.md) | 7 chapter notes + index + revision points |
| Study roadmap | [ROADMAP.md](ROADMAP.md) | 11 stages, 3 paths |
| Must-know concepts | [docs/MUST_KNOW_CONCEPTS.md](docs/MUST_KNOW_CONCEPTS.md) | 60 |
| Algorithm comparison, glossary, pitfalls | [comparison](docs/ML_ALGORITHM_COMPARISON.md), [glossary](docs/ML_GLOSSARY.md), [pitfalls](docs/COMMON_PITFALLS.md) | 144 terms, 41 pitfalls |
| Worked numerical examples | [docs/WORKED_EXAMPLES.md](docs/WORKED_EXAMPLES.md) | 15 |
| Important maths | [docs/ML_MATH.md](docs/ML_MATH.md) | 19 sections |
| Highlighted formulas | [formulae.md](formulae.md) | quick sheet |
| Interview questions | [interview/](interview/) | 11 banks, 535 answered questions across the banks, including 88 + 116 book questions, 100 flashcards, and 110 new stats, ML and case questions |
| Runnable scripts | [code/](code/README.md) | 24 (offline, built-in or synthetic data) |
| Mermaid diagrams | book notes, ML_MATH, roadmap, comparison, must-know mind map, notes 02–12, 14, 16 and 17, feature engineering, three interview banks, and [visual diagrams](VISUAL_DIAGRAMS.md) | 34 |
| Interview prep pages | [master Q&A index](INTERVIEW_QA_MASTER_INDEX.md), [gotchas](INTERVIEW_GOTCHAS.md), [from-scratch coding](interview_coding_from_scratch.md), [30-minute mocks](mock_interviews_30min.md) | 35 canonical answers, 10 coding problems, 4 mock sets |
| Glossary and diagrams | [GLOSSARY.md](GLOSSARY.md), [VISUAL_DIAGRAMS.md](VISUAL_DIAGRAMS.md) | 99 terms, 5 diagrams |

## How to use this

1. Read the note for one algorithm.
2. Glance at the highlighted formulas in [formulae.md](formulae.md), and the derivations in [docs/ML_MATH.md](docs/ML_MATH.md).
3. Answer the interview questions out loud before looking at the short answers.
4. Read the coding concepts in [notes/13-coding-concepts.md](notes/13-coding-concepts.md) and implement the primitives in [interview/coding_questions.md](interview/coding_questions.md) and the [from-scratch ML problems](interview_coding_from_scratch.md).
5. Run the matching script in [code/](code/README.md) and change one parameter to see what moves.
6. Do the linked Kaggle problem. The point is the split, metric, and error analysis, not the leaderboard.
7. Only then open the matching notebook in the course dump.

## Map

| Topic | Note | Course files |
|---|---|---|
| Core formulas (highlighted) | [formulae.md](formulae.md) | all notes |
| Important maths (derivations) | [docs/ML_MATH.md](docs/ML_MATH.md) | all notes, book ch. 4–7 |
| Types of ML, instance vs model | [notes/01-ml-landscape.md](notes/01-ml-landscape.md) | `2-Typesof+ML+technqiues.pdf`, `instance+based+vs+model+absed+learning.pdf` |
| Simple and multiple linear regression | [notes/02-linear-regression.md](notes/02-linear-regression.md) | `1-Simple+Linear+Regression.pdf`, `2-Multiple+Linear+Regression.pdf`, `height-weight.csv`, `economic_index.csv` |
| Polynomial, Ridge, Lasso, Elastic Net | [notes/03-regularization.md](notes/03-regularization.md) | `9-Polynomialregression.pdf`, `Ridge,Lasso+And+Elasticnet.pdf`, Algerian forest-fires practical |
| Logistic regression | [notes/04-logistic-regression.md](notes/04-logistic-regression.md) | `5-Logistic+Regression.pdf`, `Logistic+Regression+Implementation.ipynb` |
| KNN | [notes/05-knn.md](notes/05-knn.md) | `1,0-KNN+Classification+And+Regression.pdf`, `2.0-KD+Tree+Ball+Tree+.pdf` |
| Naive Bayes | [notes/06-naive-bayes.md](notes/06-naive-bayes.md) | `1.0-Naive+Bayes+Classifier+Indepth+Intuition.pdf`, `2.0-Variants+of+Naive+Bayes+.pdf` |
| SVM | [notes/07-svm.md](notes/07-svm.md) | `6-Support+Vector+Classifier.pdf`, `6.1-SVR.pdf`, `6.2-SVM+Kernels.pdf` |
| Decision trees | [notes/08-decision-trees.md](notes/08-decision-trees.md) | classifier and regressor PDFs, diabetes regressor notebook |
| Random forest, AdaBoost, GBM, XGBoost | [notes/09-ensembles.md](notes/09-ensembles.md) | AdaBoost, gradient boosting, XGBoost PDFs and notebooks |
| Class imbalance handling | [notes/class-imbalance.md](notes/class-imbalance.md) | breast-cancer exercise (SMOTE, undersampling) |
| K-means, hierarchical, DBSCAN | [notes/10-clustering.md](notes/10-clustering.md) | `Kmeans+clustering.pdf`, `Hierarichal+Clustering.pdf`, `DBCAN.pdf` |
| Anomaly detection and PCA | [notes/11-anomaly-and-pca.md](notes/11-anomaly-and-pca.md) | Isolation Forest, LOF, `PCA.pdf` |
| Metrics, bias/variance, cross-validation | [notes/12-metrics-and-validation.md](notes/12-metrics-and-validation.md) | performance-metrics PDFs, `Types+Of+Cross+Validation.pdf` |
| Regression inference and diagnostics (intervals, leverage, Cook's D, VIF, AIC) | [notes/14-regression-inference-and-diagnostics.md](notes/14-regression-inference-and-diagnostics.md) | book ch. 4 |
| Discriminant analysis (LDA, QDA) | [notes/15-discriminant-analysis.md](notes/15-discriminant-analysis.md) | book ch. 5 |
| Model-based clustering, scaling, mixed data (GMM, Gower) | [notes/16-model-based-clustering-and-mixed-data.md](notes/16-model-based-clustering-and-mixed-data.md) | book ch. 7 |
| Overfitting and underfitting | [notes/overfitting-underfitting.md](notes/overfitting-underfitting.md) | `8-Overfitting+And+Underfitting.pdf` |
| Practical end-to-end workflow | [notes/practical-workflow.md](notes/practical-workflow.md) | holiday package, diabetes, and other practical notebooks |
| End-to-end ML projects: structure, tracking, deployment | [notes/17-end-to-end-ml-projects.md](notes/17-end-to-end-ml-projects.md) | `mlproject-main`, `NETWORKsecurity`, `mlflow_dagshub.txt` |
| Production ML, feature stores, monitoring | [notes/18-production-ml-and-monitoring.md](notes/18-production-ml-and-monitoring.md) | industrial practices |
| Causal inference and uplift modeling | [notes/19-causal-inference-and-uplift.md](notes/19-causal-inference-and-uplift.md) | beyond pure prediction |
| Time series basics for classical ML | [notes/20-time-series-basics-for-ml.md](notes/20-time-series-basics-for-ml.md) | leakage-safe feature engineering |
| Calibration, cost-sensitive thresholds, multi-label, classical ML vs deep learning | [notes/21-calibration-cost-multilabel-classical-vs-dl.md](notes/21-calibration-cost-multilabel-classical-vs-dl.md) | applied evaluation topics |
| **MLOps for data scientists** (project structure, FastAPI+Docker, MLflow, CI/CD, monitoring) | [notes/22-mlops-for-data-scientists.md](notes/22-mlops-for-data-scientists.md) | practical production path |
| **Feature engineering deep dive** (target encoding and smoothing, frequency encoding, interactions, missing indicators, mixed types, datetime features, encoding matrix, scaling) | [notes/feature-engineering.md](notes/feature-engineering.md) | leakage-free preprocessing, with [`code/24`](code/24_feature_engineering_pipeline.py) |
| Coding concepts (stable softmax, BCE, cosine, LoRA, …) | [notes/13-coding-concepts.md](notes/13-coding-concepts.md) | from coding questions |
| Interview bank (conceptual) | [interview/questions.md](interview/questions.md) | all of the above |
| Interview bank (coding) | [interview/coding_questions.md](interview/coding_questions.md) | top-k cosine, stable softmax, BCE, top-k accuracy, Gini stump, LoRA, logistic GD, confusion matrix, cross-entropy |
| Codebasics interview questions | [interview/codebasics_questions.md](interview/codebasics_questions.md) | beginner / intermediate / advanced |
| Codebasics interview Q&A, answered (34) | [interview/codebasics_interview_qa_answers.md](interview/codebasics_interview_qa_answers.md) | beginner / intermediate / advanced + 12 Spot-the-Bug scenarios |
| Book interview questions, round 1 (88) | [interview/book_ml_questions.md](interview/book_ml_questions.md) | book ch. 1–7, math quick-fire, scenarios |
| Book interview questions, round 2 (116 + 100 flashcards) | [interview/book_ml_questions_round2.md](interview/book_ml_questions_round2.md) | EDA, sampling and leakage, regression details, imbalance, trees and boosting, unsupervised, scenarios, coding |
| Statistics interview Q&A (40) | [interview/statistics_interview_qa.md](interview/statistics_interview_qa.md) | descriptives, distributions, sampling, CIs, hypothesis tests, A/B testing, Bayes, MLE vs MAP |
| ML interview Q&A, advanced round (38) | [interview/ml_interview_qa_advanced.md](interview/ml_interview_qa_advanced.md) | missing data, leakage, calibration, ensembles, PCA, feature selection, CV variants, metrics |
| Case-study interview Q&A (12 cases + 8 Spot-the-Bug + 13 portfolio-review questions) | [interview/case_study_interview_qa.md](interview/case_study_interview_qa.md) | product and debugging cases, S13–S20 |
| Interview Q&A from a 2020 compilation (54) | [interview/interview_qa_2020_pdf.md](interview/interview_qa_2020_pdf.md) | recommenders, association rules, deployment, scale, corrections to the 2020 answers |
| Interview Q&A from a 100-question ML compilation (38) | [interview/interview_qa_100_pdf.md](interview/interview_qa_100_pdf.md) | learning theory, PCA vs ICA, Bayesian networks, neural-network basics, sequences, with a map of repeated questions |
| Runnable scripts (24) | [code/README.md](code/README.md) | book ch. 1–7, reference-course examples, interview checks, from-scratch ML, feature engineering |
| Master interview Q&A index (35 canonical answers) | [INTERVIEW_QA_MASTER_INDEX.md](INTERVIEW_QA_MASTER_INDEX.md) | map of all 11 interview banks |
| Interview gotchas | [INTERVIEW_GOTCHAS.md](INTERVIEW_GOTCHAS.md) | leakage, validation, imbalance, importance, fit, calibration traps |
| From-scratch coding problems (10) | [interview_coding_from_scratch.md](interview_coding_from_scratch.md) | NumPy implementations with expected outputs |
| Industry ML practice set (19) | [industry_ml_practice.md](industry_ml_practice.md) | From-scratch checks against scikit-learn, pipelines, leakage-safe validation, imbalance, thresholds, calibration, importance, business metrics and a model card |
| 30-minute mock interviews (4 sets) | [mock_interviews_30min.md](mock_interviews_30min.md) | timed sets with answer keys and rubric |
| Glossary (99 terms) | [GLOSSARY.md](GLOSSARY.md) | A–Z one-line definitions linked to notes |
| Visual diagrams (5) | [VISUAL_DIAGRAMS.md](VISUAL_DIAGRAMS.md) | bias–variance, ROC vs PR, trees and ensembles, splits and leakage, ridge vs lasso |
| Study roadmap | [ROADMAP.md](ROADMAP.md) | stage-by-stage route through this repo |
| Must-know concepts (60) | [docs/MUST_KNOW_CONCEPTS.md](docs/MUST_KNOW_CONCEPTS.md) | revision list with links |
| Algorithm comparison | [docs/ML_ALGORITHM_COMPARISON.md](docs/ML_ALGORITHM_COMPARISON.md) | decision flowchart and side-by-side tables |
| Glossary (144 terms) | [docs/ML_GLOSSARY.md](docs/ML_GLOSSARY.md) | book key terms in plain words |
| Common pitfalls | [docs/COMMON_PITFALLS.md](docs/COMMON_PITFALLS.md) | symptom, cause, fix |
| Worked examples (15) | [docs/WORKED_EXAMPLES.md](docs/WORKED_EXAMPLES.md) | hand calculations checked by code 20 |
| Kaggle problems | [kaggle/must-try.md](kaggle/must-try.md) | practice only |

## Book: Practical Statistics for Data Scientists (ML curriculum)

| Book chapter | Chapter note | Scripts |
|---|---|---|
| Index and book-to-repo map | [README](docs/book_notes/practical_statistics_for_data_scientists/README.md) | all |
| Ch 1–3 foundations used in ML | [00-foundations-for-ml.md](docs/book_notes/practical_statistics_for_data_scientists/00-foundations-for-ml.md) | [14](code/14_bias_variance_and_resampling.py) |
| Ch 1 and 2: EDA for features, distributions | [01-eda-for-features.md](docs/book_notes/practical_statistics_for_data_scientists/01-eda-for-features.md) | [15](code/15_eda_for_features.py) |
| Ch 2 and 3: sampling, leakage, bootstrap, experiments | [02-sampling-leakage-and-experiments.md](docs/book_notes/practical_statistics_for_data_scientists/02-sampling-leakage-and-experiments.md) | [16](code/16_sampling_leakage_experiments.py) |
| Ch 4 Regression and prediction | [ch4-regression-and-prediction.md](docs/book_notes/practical_statistics_for_data_scientists/ch4-regression-and-prediction.md) | [01](code/01_linear_regression_inference.py)–[04](code/04_nonlinear_regression.py), [17](code/17_weighted_robust_factor_regression.py) |
| Ch 5 Classification | [ch5-classification.md](docs/book_notes/practical_statistics_for_data_scientists/ch5-classification.md) | [05](code/05_naive_bayes_and_lda.py)–[08](code/08_imbalanced_data.py), [19](code/19_calibration_rare_class_and_uplift.py) |
| Ch 6 Statistical machine learning | [ch6-statistical-machine-learning.md](docs/book_notes/practical_statistics_for_data_scientists/ch6-statistical-machine-learning.md) | [09](code/09_knn_and_distances.py)–[11](code/11_boosting.py), [18](code/18_tree_pruning_and_boosting_details.py) |
| Ch 7 Unsupervised learning | [ch7-unsupervised-learning.md](docs/book_notes/practical_statistics_for_data_scientists/ch7-unsupervised-learning.md) | [12](code/12_pca.py), [13](code/13_clustering.py) |

Revision aid: [the book's key-ideas boxes, condensed](docs/book_notes/practical_statistics_for_data_scientists/revision-points.md).

Existing topic notes 02–12 and the class-imbalance and overfitting notes each gained a short "From the book" section that links here.

## Codebasics.io Takeaways

Clean, structured study notes extracted from the codebasics ML takeaway PDFs. These complement the main algorithm notes above.

| Topic | Note |
|---|---|
| ML Project Lifecycle | [notes/codebasics/ml-project-lifecycle.md](notes/codebasics/ml-project-lifecycle.md) |
| Feature Engineering | [notes/codebasics/feature-engineering.md](notes/codebasics/feature-engineering.md) |
| Supervised Regression | [notes/codebasics/supervised-regression-takeaways.md](notes/codebasics/supervised-regression-takeaways.md) |
| Supervised Classification | [notes/codebasics/supervised-classification-takeaways.md](notes/codebasics/supervised-classification-takeaways.md) |
| Ensemble Learning | [notes/codebasics/ensemble-learning-takeaways.md](notes/codebasics/ensemble-learning-takeaways.md) |
| Unsupervised Learning | [notes/codebasics/unsupervised-learning-takeaways.md](notes/codebasics/unsupervised-learning-takeaways.md) |
| Model Evaluation & Fine-Tuning | [notes/codebasics/model-evaluation-fine-tuning.md](notes/codebasics/model-evaluation-fine-tuning.md) |

## Codebasics.io Interview Q&A

Answered beginner, intermediate and advanced questions from the codebasics ML interview PDFs ("Machine Learning Interview Questions" and "Machine Learning Interview Q&A"), with trade-offs, gotchas, gradient-descent and project-step diagrams, and 12 Spot-the-Bug scenarios: [interview/codebasics_interview_qa_answers.md](interview/codebasics_interview_qa_answers.md).

## Projects already in the course dump

These stay in the old repo for now. Small, self-contained scripts for the book's concepts are in [code/](code/README.md).

- `mlproject-main`: student exam-score regression, Flask app, CatBoost.
- `NETWORKsecurity`: phishing classifier, FastAPI, MongoDB, Docker.
- `Ridge Lassso Elastic Regression Practicals`: Algerian forest-fires dataset.

## Suggested order

Metrics first if you already know the model names. Otherwise: linear regression, logistic regression, decision trees, ensembles, then KNN, Naive Bayes, SVM, clustering, anomaly detection, PCA. Finish with the coding concepts and implementations. The full stage-by-stage route is in [ROADMAP.md](ROADMAP.md). For the book track: regression diagnostics (14), discriminant analysis (15), then model-based clustering (16), and close with [docs/ML_MATH.md](docs/ML_MATH.md) and the [book interview questions](interview/book_ml_questions.md). After the core curriculum, read the production, causal, and time-series notes (18–20). The practical MLOps path is in [notes/22-mlops-for-data-scientists.md](notes/22-mlops-for-data-scientists.md).

## Interview prep shortcuts

- [Master interview Q&A index](INTERVIEW_QA_MASTER_INDEX.md): every bank mapped by topic, plus 35 canonical short answers.
- [100-question ML compilation](interview/interview_qa_100_pdf.md): 38 additional answers and links for the questions already covered elsewhere.
- [Interview gotchas](INTERVIEW_GOTCHAS.md): leakage, validation, imbalance, importance, overfitting and calibration traps.
- [From-scratch coding problems](interview_coding_from_scratch.md): 10 classic implementations, verified by [`code/23`](code/23_from_scratch_ml_checks.py).
- [30-minute mock interviews](mock_interviews_30min.md): 4 timed sets with answer keys and a scoring rubric.
- [Glossary](GLOSSARY.md) and [visual diagrams](VISUAL_DIAGRAMS.md) for quick revision.

## Related repositories

This repo is the classical machine learning hub. For neighbouring topics, use:

- [yash9614/st_aats1](https://github.com/yash9614/st_aats1): statistics foundations (EDA, probability, inference, A/B testing, regression inference).
- [yash9614/lear_deepintodl](https://github.com/yash9614/lear_deepintodl): neural networks and deep learning.
- [yash9614/generative-ai-learning-path](https://github.com/yash9614/generative-ai-learning-path): applied generative AI, LLMs and RAG.
- [yash9614/agentic-ai-learning-path](https://github.com/yash9614/agentic-ai-learning-path): agentic AI systems, LangGraph, tools and MCP.

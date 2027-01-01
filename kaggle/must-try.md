# Kaggle problems worth doing

One problem per idea. Finish a dumb baseline before a tuned model. Write down the metric and the leak you almost committed.

| Concept | Problem | Why this one | Done when |
|---|---|---|---|
| Linear regression | [House Prices](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) | Classic tabular regression, RMSLE | Linear model with a residual plot, before any tree |
| Linear regression, small | [Medical Cost Personal](https://www.kaggle.com/datasets/mirichoi0218/insurance) | Coefficients you can explain | You can say what one year of age does to predicted cost |
| Logistic regression | [Titanic](https://www.kaggle.com/competitions/titanic) | Small, leaked-feature traps, a public baseline | Logistic beats "predict the majority class" |
| Imbalanced classification | [Porto Seguro](https://www.kaggle.com/competitions/porto-seguro-safe-driver-prediction) | Rare events, Gini metric | You stop reporting accuracy |
| Decision tree | [Stroke Prediction](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) | A readable tree on a health table | Depth-3 tree drawn, recall checked |
| Tree regressor | [Diabetes dataset](https://www.kaggle.com/datasets/mathchi/diabetes-data-set) or the course diabetes notebook | Compare tree steps vs a line | RMSE of both models written down |
| Random forest / boosting | House Prices again, then [Tabular Playground](https://www.kaggle.com/competitions) from any recent season | Same data, stronger model | Forest beats the linear baseline, and you know why |
| XGBoost | [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection) | Real fraud table, heavy imbalance | A single boosted model with early stopping |
| KNN | [Digit Recognizer](https://www.kaggle.com/competitions/digit-recognizer) | Distance-based, scaling matters | k chosen on a validation curve |
| Naive Bayes | [Natural Language Processing with Disaster Tweets](https://www.kaggle.com/competitions/nlp-getting-started) | Text counts, independence assumption | Multinomial NB baseline before any embedding |
| SVM | Digit Recognizer again | Linear SVM vs RBF on pixels | You can say which kernel won and why |
| K-means | [Mall Customer Segmentation](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python) | Elbow and silhouette on two spending features | k chosen with silhouette, not by eye alone |
| DBSCAN | Same mall data, or the course DBSCAN notebook | Density vs centroid | Noise points listed, eps justified |
| PCA | Digit Recognizer | Variance vs reconstruction | 95% variance cutoff, then a classifier on the components |
| Anomaly detection | [Credit Card Fraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) | 0.17% positive, PCA features already | Isolation Forest or LOF compared with logistic regression on PR-AUC |

## Portfolio project reviews and rebuilds

These are public portfolio projects worth reading critically, then rebuilding correctly. They are unlicensed unless noted, so use them as review material and write your own code. Use the [Portfolio Project Review questions](../interview/case_study_interview_qa.md#portfolio-project-review--questions-interviewers-ask-about-your-own-projects) (P1–P13) as the checklist.

| Project | Review for | Rebuild done when |
|---|---|---|
| [Heart-Disease-Prediction-Model](https://github.com/anay-singh-gh/Heart-Disease-Prediction-Model) (academic notebook: Decision Tree vs tuned Random Forest + SMOTE) | IQR outlier removal before the split; SMOTE on near-balanced classes (165 vs 138); VIF on uncentred features including the target; CV re-run on the already tuned model; README says ~1,025 rows while the notebook loads 303 | Split first and fit outlier handling on training data only; compare with and without SMOTE; nested or repeated CV for the tuned model; README numbers copied from outputs |
| [Loan-Approval-Eligibility-and-Amount-Prediction-Model](https://github.com/anay-singh-gh/Loan-Approval-Eligibility-and-Amount-Prediction-Model) (two-stage: approval classification, then amount regression on approved rows) | ~98% accuracy and AUC ~0.999 left unquestioned; `scale_pos_weight` = neg/pos although Approved is the majority; CV run on the full data including test rows; deprecated `mean_squared_error(..., squared=False)`; second stage evaluated only on actually approved rows | Credit-score baseline compared with the model; CV on training data only; `root_mean_squared_error`; combined two-stage pipeline evaluated end to end; calibration checked before risk bands |
| [Employee-Segmentation-Clustering-Model](https://github.com/anay-singh-gh/Employee-Segmentation-Clustering-Model) (MIT-licensed KMeans pipeline with honest limitations) | Good practice: outcome kept out of the clustering features, several K criteria including seed stability, candid limitations. Gaps it names itself: silhouette 0.086, segment names tied to cluster IDs, protected attributes as features, stability across seeds only | Bootstrap stability for each K; effect size (Cramér's V) next to the chi-square; cluster-to-name matching that survives retraining; a version without gender and marital status compared |

Course datasets if you do not want an account yet: `height-weight.csv`, `economic_index.csv`, `cardekho_imputated.csv`, `Travel.csv`, Algerian forest fires, and the phishing tables in `NETWORKsecurity`.

Skip leaderboard chasing. A written error analysis is the deliverable.

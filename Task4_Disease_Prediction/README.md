# Task 4: Disease Prediction from Medical Data

**Student:** Santhosh Devappa Dubari (CA/DF1/516584) | CodeAlpha Machine Learning Internship

## Objective
Predict disease (malignant vs benign breast tumour) from medical measurements, to support early screening. Learning/research model only — not a diagnostic tool.

## Dataset
**Breast Cancer Wisconsin (Diagnostic)** — real public dataset bundled with scikit-learn: 569 patients, 30 numeric features computed from digitised fine-needle aspirate (FNA) images (radius, texture, perimeter, area, smoothness, concavity, etc.). 212 malignant / 357 benign.

## Approach
1. Stratified 80/20 train-test split.
2. Compare Logistic Regression (scaled), Decision Tree, Random Forest.
3. Evaluate with accuracy, precision, recall, F1, ROC-AUC and confusion matrix. Recall on the malignant class is emphasised — missing a malignant case is the costly error.

## Results (real run, see results.txt)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.9649 | 0.9750 | 0.9286 | 0.9512 | **0.9960** |
| Decision Tree | 0.9211 | 0.9459 | 0.8333 | 0.8861 | 0.9448 |
| Random Forest | **0.9737** | 1.0000 | 0.9286 | 0.9630 | 0.9944 |

Best ROC-AUC: **Logistic Regression, 0.9960**; best accuracy: Random Forest, 97.37%. Top predictors: worst perimeter, worst area, worst concave points.

## Run
```bash
pip install -r ../requirements.txt
python disease_prediction.py
```
Outputs: `results.txt`, `disease_prediction_results.png`, `feature_importance.png`.

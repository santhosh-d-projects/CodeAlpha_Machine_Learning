# Task 1: Credit Scoring Model

**Student:** Santhosh Devappa Dubari (CA/DF1/516584) | CodeAlpha Machine Learning Internship

## Objective
Predict whether a loan applicant is a good or bad credit risk from applicant attributes (income/employment, credit history, loan amount, duration, housing, age, etc.).

## Dataset
UCI Statlog **German Credit Data** — real public dataset, 1,000 applicants (700 good / 300 bad), 20 attributes. Downloaded automatically from UCI on first run and cached as `german_credit.csv`. Source: https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data

## Approach
1. One-hot encode categorical attributes (48 features after encoding).
2. Stratified 80/20 train-test split.
3. Compare Logistic Regression (scaled), Decision Tree, Random Forest.
4. Evaluate with accuracy, precision, recall, F1, ROC-AUC and confusion matrix — ROC-AUC matters most for credit scoring since ranking default risk is the goal.

## Results (real run, see results.txt)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.7850 | 0.6604 | 0.5833 | 0.6195 | **0.8000** |
| Decision Tree | 0.6600 | 0.4394 | 0.4833 | 0.4603 | 0.6802 |
| Random Forest | 0.7850 | 0.7742 | 0.4000 | 0.5275 | 0.7948 |

Best: **Logistic Regression, ROC-AUC 0.800**. Top predictors: credit amount, duration, age, checking-account status.

## Run
```bash
pip install -r ../requirements.txt
python credit_scoring.py
```
Outputs: `results.txt`, `credit_scoring_results.png` (confusion matrix + ROC), `feature_importance.png`.

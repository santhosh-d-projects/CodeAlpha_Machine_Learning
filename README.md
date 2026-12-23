# CodeAlpha Machine Learning Internship — Tasks

**Student:** Santhosh Devappa Dubari
**Student ID:** CA/DF1/516584
**Domain:** Machine Learning
**Batch:** 15 December 2026 – 15 January 2027

All four assigned tasks are completed (2–3 were mandatory). Each task folder contains a runnable Python script, README, `results.txt` with real measured metrics, and result plots.

| Task | Folder | Dataset | Best model | Key result |
|---|---|---|---|---|
| 1. Credit Scoring Model | `Task1_Credit_Scoring/` | UCI German Credit (real, 1,000 applicants) | Logistic Regression | ROC-AUC **0.800**, Accuracy 78.50% |
| 2. Emotion Recognition from Speech | `Task2_Emotion_Recognition_Speech/` | Synthetic demo speech (720 utterances, 6 emotions) — see honesty note in task README | Logistic Regression | Accuracy **85.42%** (synthetic) |
| 3. Handwritten Character Recognition | `Task3_Handwritten_Character_Recognition/` | sklearn Digits (real, 1,797 handwritten digits) | SVM (RBF) | Accuracy **97.50%** |
| 4. Disease Prediction from Medical Data | `Task4_Disease_Prediction/` | Breast Cancer Wisconsin (real, 569 patients) | Logistic Regression / Random Forest | ROC-AUC **0.996**, Accuracy 97.37% |

Every task compares Logistic Regression, Decision Tree and Random Forest (Task 3 also SVM) and reports accuracy, precision, recall, F1, ROC-AUC (binary tasks) and confusion matrices. All metrics in this repo are from actual script runs — see each `results.txt`.

## How to run
```bash
pip install -r requirements.txt
python Task1_Credit_Scoring/credit_scoring.py
python Task2_Emotion_Recognition_Speech/emotion_recognition.py
python Task3_Handwritten_Character_Recognition/handwritten_recognition.py
python Task4_Disease_Prediction/disease_prediction.py
```

## Tech stack
Python, scikit-learn, pandas, NumPy, SciPy, Matplotlib.

## Submission
Upload this folder as a public GitHub repository, then submit the repository link with Student ID **CA/DF1/516584** in the CodeAlpha submission form: https://forms.gle/1RKPCV5zSgwHgdan7

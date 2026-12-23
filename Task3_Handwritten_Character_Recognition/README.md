# Task 3: Handwritten Character Recognition

**Student:** Santhosh Devappa Dubari (CA/DF1/516584) | CodeAlpha Machine Learning Internship

## Objective
Recognise handwritten characters (digits 0-9) from grayscale images.

## Dataset
scikit-learn **Digits** dataset — real handwritten digits, 1,797 samples of 8x8 grayscale images (64 pixel features), an MNIST-style benchmark bundled with scikit-learn (no download needed).

## Approach
1. Flatten each 8x8 image to 64 pixel-intensity features.
2. Stratified 80/20 train-test split.
3. Compare Logistic Regression, Decision Tree, Random Forest and SVM (RBF).
4. Evaluate with accuracy, macro precision/recall/F1, per-class report and confusion matrix.

## Results (real run, see results.txt)
| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---|---|---|---|
| Logistic Regression | 0.9722 | 0.9721 | 0.9719 | 0.9719 |
| Decision Tree | 0.8250 | 0.8236 | 0.8242 | 0.8230 |
| Random Forest | 0.9694 | 0.9700 | 0.9691 | 0.9689 |
| SVM (RBF) | **0.9750** | 0.9760 | 0.9748 | 0.9748 |

Best: **SVM (RBF), 97.50% accuracy**.

## Run
```bash
pip install -r ../requirements.txt
python handwritten_recognition.py
```
Outputs: `results.txt`, `sample_digits.png`, `handwritten_results.png`, `predictions.png`.

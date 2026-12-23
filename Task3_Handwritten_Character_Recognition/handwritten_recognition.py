"""
Task 3: Handwritten Character Recognition
CodeAlpha Machine Learning Internship
Student: Santhosh Devappa Dubari (CA/DF1/516584)

Dataset: scikit-learn Digits dataset - real handwritten digits (1797 samples,
8x8 grayscale images, classes 0-9), a small MNIST-style benchmark.
Models compared: Logistic Regression, Decision Tree, Random Forest (+ SVM).
"""
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, ConfusionMatrixDisplay, classification_report)

HERE = os.path.dirname(os.path.abspath(__file__))

def main():
    digits = load_digits()
    X, y = digits.data, digits.target
    print(f"Dataset shape: {X.shape} (1797 images of 8x8 pixels), classes 0-9")
    X_train, X_test, y_train, y_test, img_train, img_test = train_test_split(
        X, y, digits.images, test_size=0.2, random_state=42, stratify=y)

    # Sample images plot
    fig, axes = plt.subplots(2, 5, figsize=(9, 4))
    for ax, img, label in zip(axes.ravel(), digits.images[:10], digits.target[:10]):
        ax.imshow(img, cmap="gray_r"); ax.set_title(f"Label: {label}"); ax.axis("off")
    fig.suptitle("Sample Handwritten Digits (8x8)"); plt.tight_layout()
    plt.savefig(os.path.join(HERE, "sample_digits.png"), dpi=150)

    models = {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC()),
    }
    lines, results, fitted = [], {}, {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        m = dict(accuracy=accuracy_score(y_test, pred),
                 precision=precision_score(y_test, pred, average="macro", zero_division=0),
                 recall=recall_score(y_test, pred, average="macro", zero_division=0),
                 f1=f1_score(y_test, pred, average="macro", zero_division=0))
        results[name], fitted[name] = m, model
        line = (f"{name:22s} Acc={m['accuracy']:.4f} Prec(macro)={m['precision']:.4f} "
                f"Rec(macro)={m['recall']:.4f} F1(macro)={m['f1']:.4f}")
        print(line); lines.append(line)

    best = max(results, key=lambda k: results[k]["accuracy"])
    pred = fitted[best].predict(X_test)
    lines.append(f"\nBest model by accuracy: {best} ({results[best]['accuracy']:.4f})")
    print(lines[-1])
    print("\nClassification report (best model):\n", classification_report(y_test, pred))
    lines.append("\nClassification report (best model):\n" + classification_report(y_test, pred))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ConfusionMatrixDisplay(confusion_matrix(y_test, pred),
                           display_labels=list(range(10))).plot(ax=axes[0], cmap="Greens", colorbar=False)
    axes[0].set_title(f"Confusion Matrix - {best}")
    names = list(results); accs = [results[n]["accuracy"] for n in names]
    axes[1].barh(names, accs, color="#2D4734"); axes[1].set_xlim(0.7, 1.0)
    axes[1].set_xlabel("Accuracy"); axes[1].set_title("Model Accuracy Comparison")
    for i, a in enumerate(accs): axes[1].text(a + 0.002, i, f"{a:.3f}", va="center")
    plt.tight_layout(); plt.savefig(os.path.join(HERE, "handwritten_results.png"), dpi=150)

    # Show some predictions
    fig, axes = plt.subplots(2, 5, figsize=(9, 4))
    for ax, img, true, p in zip(axes.ravel(), img_test[:10], y_test[:10], pred[:10]):
        ax.imshow(img, cmap="gray_r"); ax.axis("off")
        ax.set_title(f"True {true} / Pred {p}", color="green" if true == p else "red")
    fig.suptitle(f"Predictions - {best}"); plt.tight_layout()
    plt.savefig(os.path.join(HERE, "predictions.png"), dpi=150)

    with open(os.path.join(HERE, "results.txt"), "w") as f:
        f.write("Task 3: Handwritten Character Recognition\n"
                "Dataset: sklearn Digits (1797 handwritten 8x8 digit images)\n\n"
                + "\n".join(lines) + "\n")

if __name__ == "__main__":
    main()

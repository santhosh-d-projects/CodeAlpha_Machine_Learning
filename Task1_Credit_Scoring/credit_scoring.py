"""
Task 1: Credit Scoring Model
CodeAlpha Machine Learning Internship
Student: Santhosh Devappa Dubari (CA/DF1/516584)

Dataset: UCI Statlog German Credit Data (real public dataset, 1000 applicants).
Target: good credit (1) vs bad credit (2) -> mapped to 0 = good, 1 = bad (default risk).
Models compared: Logistic Regression, Decision Tree, Random Forest.
"""
import os, urllib.request
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, RocCurveDisplay)

HERE = os.path.dirname(os.path.abspath(__file__))
URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data"
COLS = ["checking_status","duration_months","credit_history","purpose","credit_amount",
        "savings_status","employment_since","installment_rate","personal_status_sex",
        "other_debtors","residence_since","property","age","other_installment_plans",
        "housing","existing_credits","job","dependents","telephone","foreign_worker","target"]

def load_data():
    cache = os.path.join(HERE, "german_credit.csv")
    if os.path.exists(cache):
        return pd.read_csv(cache)
    print("Downloading UCI German Credit dataset...")
    urllib.request.urlretrieve(URL, os.path.join(HERE, "german.data"))
    df = pd.read_csv(os.path.join(HERE, "german.data"), sep=r"\s+", header=None, names=COLS)
    df.to_csv(cache, index=False)
    return df

def main():
    df = load_data()
    print(f"Dataset shape: {df.shape}")
    print(df["target"].value_counts().rename({1:"good",2:"bad"}))
    y = (df["target"] == 2).astype(int)          # 1 = bad credit / default risk
    X = pd.get_dummies(df.drop(columns=["target"]), drop_first=True)
    print(f"Features after one-hot encoding: {X.shape[1]}")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    models = {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
    }
    lines, results, fitted = [], {}, {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred, proba = model.predict(X_test), model.predict_proba(X_test)[:, 1]
        m = dict(accuracy=accuracy_score(y_test, pred),
                 precision=precision_score(y_test, pred, zero_division=0),
                 recall=recall_score(y_test, pred, zero_division=0),
                 f1=f1_score(y_test, pred, zero_division=0),
                 roc_auc=roc_auc_score(y_test, proba))
        results[name], fitted[name] = m, model
        line = (f"{name:22s} Acc={m['accuracy']:.4f} Prec={m['precision']:.4f} "
                f"Rec={m['recall']:.4f} F1={m['f1']:.4f} ROC-AUC={m['roc_auc']:.4f}")
        print(line); lines.append(line)
        print("Confusion matrix:\n", confusion_matrix(y_test, pred))

    best = max(results, key=lambda k: results[k]["roc_auc"])
    lines.append(f"\nBest model by ROC-AUC: {best} ({results[best]['roc_auc']:.4f})")
    print(lines[-1])

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ConfusionMatrixDisplay.from_estimator(fitted[best], X_test, y_test, ax=axes[0],
                                          display_labels=["Good", "Bad"], cmap="Blues")
    axes[0].set_title(f"Confusion Matrix - {best}")
    for name, model in fitted.items():
        RocCurveDisplay.from_estimator(model, X_test, y_test, ax=axes[1], name=name)
    axes[1].set_title("ROC Curves"); axes[1].plot([0,1],[0,1],"--",color="grey")
    plt.tight_layout(); plt.savefig(os.path.join(HERE, "credit_scoring_results.png"), dpi=150)

    rf = fitted["Random Forest"]
    imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False).head(10)
    plt.figure(figsize=(9, 5)); imp[::-1].plot(kind="barh", color="#2D4734")
    plt.title("Top 10 Feature Importances (Random Forest)"); plt.tight_layout()
    plt.savefig(os.path.join(HERE, "feature_importance.png"), dpi=150)
    print("\nTop features:\n", imp.round(4).to_string())
    lines.append("\nTop 10 features:\n" + imp.round(4).to_string())

    with open(os.path.join(HERE, "results.txt"), "w") as f:
        f.write("Task 1: Credit Scoring Model\nDataset: UCI German Credit (1000 rows)\n\n" + "\n".join(lines) + "\n")

if __name__ == "__main__":
    main()

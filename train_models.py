"""
Train the five classification models required for Machine Learning Assignment 2.

Dataset:
    Breast Cancer Wisconsin (Diagnostic), UCI Machine Learning Repository.
    The dataset is also bundled with scikit-learn as load_breast_cancer().
"""

from pathlib import Path
import joblib
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score, recall_score,
    f1_score, matthews_corrcoef
)

BASE = Path(__file__).resolve().parent
MODEL_DIR = BASE / "model"
MODEL_DIR.mkdir(exist_ok=True)

# UCI Breast Cancer Wisconsin (Diagnostic) dataset.
data = load_breast_cancer(as_frame=True)
X = data.data.copy()

# sklearn encodes malignant=0 and benign=1.
# We use malignant=1 and benign=0 for this project.
y = 1 - data.target.copy()

print(f"Dataset shape: {X.shape}")
print(f"Number of features: {X.shape[1]}")
print(f"Number of instances: {X.shape[0]}")
print(f"Missing values: {int(X.isna().sum().sum())}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=5000, random_state=42))
    ]),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "kNN": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", KNeighborsClassifier(n_neighbors=5))
    ]),
    "Naive Bayes": GaussianNB(),
    "Random Forest": RandomForestClassifier(
        n_estimators=300, random_state=42
    ),
}

file_names = {
    "Logistic Regression": "logistic_regression.pkl",
    "Decision Tree": "decision_tree.pkl",
    "kNN": "knn.pkl",
    "Naive Bayes": "naive_bayes.pkl",
    "Random Forest": "random_forest.pkl",
}

results = []

for name, model in models.items():
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    row = {
        "ML Model Name": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "AUC": roc_auc_score(y_test, y_prob),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1": f1_score(y_test, y_pred, zero_division=0),
        "MCC": matthews_corrcoef(y_test, y_pred),
    }
    results.append(row)

    joblib.dump(model, MODEL_DIR / file_names[name])
    print(f"Saved: {file_names[name]}")

results_df = pd.DataFrame(results)
results_df.to_csv(BASE / "model_results.csv", index=False)

test_data = X_test.copy()
test_data["target"] = y_test.to_numpy()
test_data.to_csv(BASE / "test_data.csv", index=False)

print("\nModel Performance")
print(results_df.round(4).to_string(index=False))
print("\nCreated test_data.csv and model files.")

# Machine Learning Assignment 2 — Classification Model Comparison

## 1. Problem Statement

Implement multiple classification models on one public classification dataset, evaluate their performance using the required metrics, and build an interactive Streamlit application that allows a user to upload test data, select a model, and view evaluation results.

This project implements the five classification models explicitly listed in the assignment:
1. Logistic Regression
2. Decision Tree Classifier
3. K-Nearest Neighbor (kNN) Classifier
4. Gaussian Naive Bayes
5. Random Forest (Ensemble)

## 2. Dataset Description

**Dataset:** Breast Cancer Wisconsin (Diagnostic)

**Source:** UCI Machine Learning Repository  
https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic

The dataset contains **569 instances and 30 real-valued features**, satisfying the assignment requirement of at least 500 instances and 12 features. It is a binary classification problem. The original diagnosis labels are M (malignant) and B (benign).

For this project, the target is encoded as:
- `1` = malignant
- `0` = benign

There are no missing values in the dataset.

The dataset is loaded using the corresponding dataset bundled with scikit-learn (`load_breast_cancer`), which contains the same Breast Cancer Wisconsin Diagnostic data. The project uses a stratified 80:20 train/test split with `random_state=42`.

## 3. GitHub Repository Link

**GitHub Repository:**

[ML-Assignment-2 GitHub Repository](https://github.com/MaheshBeduduru/ML-Assignment-2)

## 4. Models Used and Evaluation Results

The following metrics are calculated for every model:
- Accuracy
- AUC Score
- Precision
- Recall
- F1 Score
- Matthews Correlation Coefficient (MCC)

### Comparison Table

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.9649 | 0.9960 | 0.9750 | 0.9286 | 0.9512 | 0.9245 |\n| Decision Tree | 0.9298 | 0.9246 | 0.9048 | 0.9048 | 0.9048 | 0.8492 |\n| kNN | 0.9561 | 0.9823 | 0.9744 | 0.9048 | 0.9383 | 0.9058 |\n| Naive Bayes | 0.9386 | 0.9934 | 1.0000 | 0.8333 | 0.9091 | 0.8715 |\n| Random Forest | 0.9737 | 0.9944 | 1.0000 | 0.9286 | 0.9630 | 0.9442 |\n
### Observations on Model Performance

| ML Model Name | Observation about model performance |
|---|---|
| Logistic Regression | Shows the strongest overall performance in this experiment, with the highest accuracy, precision, recall, F1 and MCC. The scaling pipeline is suitable for the numerical features. |
| Decision Tree | Provides a simple, interpretable nonlinear model, but its test performance is lower than the other models in this split, suggesting weaker generalization. |
| kNN | Performs strongly after feature scaling. Its distance-based approach benefits from standardized features, although it remains below Logistic Regression on the main metrics. |
| Naive Bayes | Provides good classification and very strong AUC. Its performance is competitive, although the simplifying independence assumption limits some metrics compared with the best model. |
| Random Forest (Ensemble) | Achieves a very strong AUC and robust classification performance. It is competitive with kNN and Naive Bayes but is slightly behind Logistic Regression on this test split. |
| **Overall Winner** | **Random Forest** is the overall winner for this experiment based on the strongest combined classification metrics. |

## 5. Streamlit Application

The application provides:
- CSV test-data upload
- Model-selection dropdown
- Accuracy, AUC, Precision, Recall, F1 and MCC display
- Confusion matrix
- Classification report
- Uploaded test-data preview

### Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Upload the generated `test_data.csv` file in the application.

## Project Structure

```text
ML_Assignment_2/
├── app.py
├── train_models.py
├── requirements.txt
├── README.md
├── test_data.csv
├── model_results.csv
└── model/
    ├── logistic_regression.pkl
    ├── decision_tree.pkl
    ├── knn.pkl
    ├── naive_bayes.pkl
    └── random_forest.pkl
```

## Streamlit App Link

**Live Streamlit App:**

[Open the Live Streamlit App](https://ml-assignment-2-br5cdmrekos97umgdsdkf.streamlit.app/)

## Reproducibility

- Train/test split: 80:20
- `random_state=42`
- kNN: `n_neighbors=5`
- Random Forest: `n_estimators=300`
- StandardScaler is used within pipelines for Logistic Regression and kNN.

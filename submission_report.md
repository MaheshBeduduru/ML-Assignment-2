# Machine Learning Assignment 2 — Final Submission

## 1. GitHub Repository Link

<GITHUB_REPOSITORY_LINK>

## 2. Live Streamlit App Link

<STREAMLIT_APP_LINK>

## 3. BITS Virtual Lab Screenshot

Insert ONE screenshot showing successful execution of the assignment in BITS Virtual Lab here.

## 4. README Content

### Problem Statement
Implement and evaluate multiple classification models on one public dataset and demonstrate the results through an interactive Streamlit application.

### Dataset Description
Breast Cancer Wisconsin (Diagnostic), UCI Machine Learning Repository.

- Instances: 569
- Features: 30
- Classification: Binary
- Target encoding used in this project: 1 = malignant, 0 = benign
- Missing values: None

### Model Comparison

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.9649 | 0.9960 | 0.9750 | 0.9286 | 0.9512 | 0.9245 |\n| Decision Tree | 0.9298 | 0.9246 | 0.9048 | 0.9048 | 0.9048 | 0.8492 |\n| kNN | 0.9561 | 0.9823 | 0.9744 | 0.9048 | 0.9383 | 0.9058 |\n| Naive Bayes | 0.9386 | 0.9934 | 1.0000 | 0.8333 | 0.9091 | 0.8715 |\n| Random Forest | 0.9737 | 0.9944 | 1.0000 | 0.9286 | 0.9630 | 0.9442 |\n
### Observations

- Logistic Regression: Shows the strongest overall performance in this experiment, with the highest accuracy, precision, recall, F1 and MCC. The scaling pipeline is suitable for the numerical features.
- Decision Tree: Provides a simple, interpretable nonlinear model, but its test performance is lower than the other models in this split, suggesting weaker generalization.
- kNN: Performs strongly after feature scaling. Its distance-based approach benefits from standardized features, although it remains below Logistic Regression on the main metrics.
- Naive Bayes: Provides good classification and very strong AUC. Its performance is competitive, although the simplifying independence assumption limits some metrics compared with the best model.
- Random Forest: Achieves a very strong AUC and robust classification performance. It is competitive with kNN and Naive Bayes but is slightly behind Logistic Regression on this test split.
- Overall Winner: Random Forest

### Streamlit Features

1. Dataset upload option (CSV)
2. Model selection dropdown
3. Evaluation metrics
4. Confusion matrix and classification report

## 5. Final Verification

- GitHub repository link works
- Streamlit app link works
- App loads without errors
- Test CSV uploads successfully
- All five models are selectable
- All six metrics are displayed
- Confusion matrix/classification report is displayed
- BITS Virtual Lab screenshot inserted
- README content included in this PDF

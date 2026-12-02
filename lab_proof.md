# Lab Proof

## 1. Goal and Changed Artifacts
- **Goal:** Build and evaluate KNN models on the breast cancer dataset (Part 1) and the Telco customer churn dataset (Part 2), comparing different values of `K`.
- **Artifacts:**
  - Part 1: [`breast_cancer_knn.py`](./breast_cancer_knn.py), [`feature_distributions.png`](./feature_distributions.png), [`knn_k_comparison.png`](./knn_k_comparison.png)
  - Part 2: [`churn_prediction.py`](./churn_prediction.py), [`data/telco_churn.csv`](./data/telco_churn.csv), [`churn_distributions.png`](./churn_distributions.png), [`churn_knn_k_comparison.png`](./churn_knn_k_comparison.png)

## 2. Run and Evidence
- **Part 1 (`python breast_cancer_knn.py`):**
  - Used the sklearn breast cancer dataset (569 samples, 30 features) with an 80/20 stratified split.
  - At `K=5`: Test Accuracy `0.9123`, Precision `0.9429`, Recall `0.9167`. Best `K=9` reached `0.9386` accuracy.
- **Part 2 (`python churn_prediction.py`):**
  - Used `data/telco_churn.csv` (7,043 rows), cleaned `TotalCharges`, one-hot encoded categoricals, and scaled features.
  - At `K=5`: Test Accuracy `0.7473`, Precision `0.5253`, Recall `0.5000`. Best `K=11` reached `0.7729` accuracy (`0.5481` recall).

## 3. Final Output
- Part 1 passed the >90% test accuracy target (`93.86%` at `K=9`).
- Part 2 showed `tenure`, `InternetService_Fiber optic`, `Contract_Two year`, and `PaymentMethod_Electronic check` as the strongest churn correlates.

## 4. Limitation
- `TotalCharges` contained 11 blank strings stored as text, and class imbalance (`26.5%` churn) kept KNN recall moderate (`0.5481` at `K=11`).

## 5. Reusable Rule
- Always check `object` columns that look numeric with `pd.to_numeric(..., errors="coerce")` and scale features before running distance-based models like KNN.

# Customer Churn Prediction

An end-to-end machine learning pipeline that predicts whether a telecom subscriber will **churn** (`Churn = Yes` / `1`) or **stay** (`Churn = No` / `0`). Built with **Scikit-learn** and **XGBoost**, this project handles mixed tabular data, addresses class imbalance, benchmarks three classifiers, ranks key churn drivers, and saves the best-performing pipeline for reuse.

---

## Project Overview

- **Problem Type:** Supervised Binary Classification (`0` = No Churn, `1` = Churn)
- **Dataset:** [Telco Customer Churn Dataset on Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (`WA_Fn-UseC_-Telco-Customer-Churn.csv`)
- **Models Benchmarked:**
  - **Logistic Regression** (interpretable linear baseline with `class_weight="balanced"`)
  - **Random Forest** (bagged tree ensemble with `class_weight="balanced"`)
  - **XGBoost** (gradient-boosted trees with `scale_pos_weight`)
- **Preprocessing Pipeline (`ColumnTransformer` + `Pipeline`):**
  - Drops identifier column (`customerID`).
  - Cleans the `TotalCharges` column (converts blank strings to `NaN`, then numeric).
  - Normalizes the `Churn` target cleanly to binary `0`/`1`.
  - **Numeric Features:** Median imputation + `StandardScaler`.
  - **Categorical Features:** Most-frequent imputation + `OneHotEncoder(handle_unknown="ignore")`.
- **Evaluation & Diagnostics:**
  - Evaluates models using Stratified K-Fold Cross-Validation (`CV F1`) and holdout test metrics (`Accuracy`, `Precision`, `Recall`, `F1-Score`, and `ROC-AUC`).
  - Outputs a confusion matrix, full classification report, and the **top 12 most important features** driving churn.
  - Serializes the winning pipeline to `churn_model_pipeline.joblib` using `joblib`.

---

## Project Structure

```text
customer-churn-prediction/
├── .gitignore
├── README.md
├── requirements.txt
├── churn_prediction.py
├── WA_Fn-UseC_-Telco-Customer-Churn.csv   
└── churn_model_pipeline.joblib            
```

---

## Setup & Installation (VS Code)

1. **Open the project folder** in VS Code and open the integrated terminal (`Ctrl + ~`).

2. **Create and activate a virtual environment (`.venv`):**
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   # On Linux/macOS: source .venv/bin/activate
   ```
   *(If PowerShell blocks script execution, run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` first.)*

3. **Select the `.venv` interpreter in VS Code:**
   - Press `Ctrl + Shift + P` and select **`Python: Select Interpreter`**.
   - Choose **`.venv\Scripts\python.exe`** so Pylance resolves all imports cleanly.

4. **Install dependencies:**
   ```powershell
   pip install joblib numpy pandas scikit-learn xgboost
   ```
   *(Optional: generate `requirements.txt` after installing with `pip freeze > requirements.txt`.)*

5. **Add the dataset:**
   Download `WA_Fn-UseC_-Telco-Customer-Churn.csv` from [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) and place it in the project root folder next to `churn_prediction.py`. *(If the CSV is missing, the script falls back to a small built-in sample dataset for quick testing.)*

---

## Usage

Run the training and evaluation pipeline with `(.venv)` active:

```powershell
python churn_prediction.py
```

The script will:
1. Load and clean the dataset.
2. Run stratified cross-validation and holdout evaluation across all three models.
3. Print the benchmark table, confusion matrix, classification report, and top churn drivers for the winning model.
4. Save the best pipeline to `churn_model_pipeline.joblib`.

---

## Model Benchmark

Run `churn_prediction.py` on the full Telco dataset in your VS Code terminal, then paste the printed metrics below:

| Model | CV F1 | Test Acc | Prec | Rec | F1 | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | *paste score* | *paste score* | *paste score* | *paste score* | *paste score* | *paste score* |
| Random Forest | *paste score* | *paste score* | *paste score* | *paste score* | *paste score* | *paste score* |
| XGBoost | *paste score* | *paste score* | *paste score* | *paste score* | *paste score* | *paste score* |
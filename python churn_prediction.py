from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

MODEL_PATH = Path("churn_model_pipeline.joblib")


def load_churn_data() -> pd.DataFrame:
    """Load the Telco Customer Churn CSV if present, else fall back to sample rows."""
    candidate_paths = [
        Path("WA_Fn-UseC_-Telco-Customer-Churn.csv"),
        Path("churn.csv"),
        Path("telco_churn.csv"),
    ]
    for path in candidate_paths:
        if path.exists():
            df = pd.read_csv(path)
            break
    else:
        df = pd.DataFrame(
            {
                "customerID": [f"C{i:04d}" for i in range(1, 21)],
                "gender": ["Female", "Male"] * 10,
                "SeniorCitizen": [0, 1, 0, 0, 1, 0, 0, 1, 0, 0] * 2,
                "Partner": ["Yes", "No"] * 10,
                "Dependents": ["No", "Yes"] * 10,
                "tenure": [1, 34, 2, 45, 5, 60, 3, 24, 12, 48] * 2,
                "PhoneService": ["Yes"] * 20,
                "MultipleLines": ["No", "Yes", "No", "No", "Yes"] * 4,
                "InternetService": ["Fiber optic", "DSL", "Fiber optic", "DSL", "No"] * 4,
                "OnlineSecurity": ["No", "Yes", "No", "Yes", "No internet service"] * 4,
                "TechSupport": ["No", "Yes", "No", "Yes", "No internet service"] * 4,
                "Contract": [
                    "Month-to-month",
                    "One year",
                    "Month-to-month",
                    "Two year",
                    "Month-to-month",
                ]
                * 4,
                "PaperlessBilling": ["Yes", "No", "Yes", "No", "Yes"] * 4,
                "PaymentMethod": [
                    "Electronic check",
                    "Mailed check",
                    "Electronic check",
                    "Credit card (automatic)",
                    "Bank transfer (automatic)",
                ]
                * 4,
                "MonthlyCharges": [85.0, 56.95, 79.5, 42.3, 20.5, 99.2, 74.0, 65.1, 55.0, 88.4]
                * 2,
                "TotalCharges": [
                    "85.0",
                    "1889.5",
                    "159.0",
                    "1840.75",
                    " ",
                    "5952.0",
                    "222.0",
                    "1562.4",
                    "660.0",
                    "4243.2",
                ]
                * 2,
                "Churn": ["Yes", "No", "Yes", "No", "No", "No", "Yes", "No", "No", "No"] * 2,
            }
        )

    # Drop identifier column if present
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    # Clean TotalCharges quirk (blank strings in Telco dataset become NaN)
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(
            df["TotalCharges"].astype(str).str.strip().replace("", np.nan),
            errors="coerce",
        )

    # Normalize target to binary 0/1
    df = df.dropna(subset=["Churn"]).copy()
    if pd.api.types.is_bool_dtype(df["Churn"]):
        df["Churn"] = df["Churn"].astype(int)
    elif not pd.api.types.is_numeric_dtype(df["Churn"]):
        normalized = df["Churn"].astype(str).str.strip().str.lower()
        df["Churn"] = normalized.map(
            {"no": 0, "yes": 1, "0": 0, "1": 1, "false": 0, "true": 1}
        )

    df = df.dropna(subset=["Churn"]).copy()
    df["Churn"] = df["Churn"].astype(int)
    return df


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Scale numerical features and one-hot encode categorical features."""
    numeric_cols = X.select_dtypes(
        include=["int64", "float64", "int32", "float32", "uint8", "int8"]
    ).columns.tolist()
    categorical_cols = X.select_dtypes(
        include=["object", "category", "bool", "string"]
    ).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_cols),
            ("cat", categorical_pipeline, categorical_cols),
        ]
    )


def get_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Extract transformed feature names after preprocessing."""
    names = []
    for name, transformer, _ in preprocessor.transformers_:
        if name == "remainder" and transformer == "drop":
            continue
        if hasattr(transformer, "get_feature_names_out"):
            names.extend(transformer.get_feature_names_out().tolist())
        elif hasattr(transformer, "named_steps"):
            last_step = list(transformer.named_steps.values())[-1]
            if hasattr(last_step, "get_feature_names_out"):
                names.extend(last_step.get_feature_names_out().tolist())
    return names


def print_top_features(fitted_pipeline: Pipeline, top_n: int = 12) -> None:
    """Display top features driving churn predictions."""
    preprocessor = fitted_pipeline.named_steps["prep"]
    clf = fitted_pipeline.named_steps["clf"]
    feature_names = get_feature_names(preprocessor)

    if len(feature_names) == 0:
        return

    if hasattr(clf, "feature_importances_"):
        importances = clf.feature_importances_
        idx = np.argsort(importances)[::-1][:top_n]
        print(f"\nTop {min(top_n, len(idx))} Features by Importance ({type(clf).__name__}):")
        for i in idx:
            print(f"  {feature_names[i]:35s} -> {importances[i]:.4f}")
    elif hasattr(clf, "coef_"):
        coefs = clf.coef_[0]
        idx = np.argsort(np.abs(coefs))[::-1][:top_n]
        print(f"\nTop {min(top_n, len(idx))} Features by |Coefficient| ({type(clf).__name__}):")
        for i in idx:
            direction = "increases churn" if coefs[i] > 0 else "decreases churn"
            print(f"  {feature_names[i]:35s} -> {coefs[i]:+.4f} ({direction})")


def main() -> None:
    df = load_churn_data()
    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    pos_count = int((y == 1).sum())
    neg_count = int((y == 0).sum())
    scale_pos_weight = (neg_count / pos_count) if pos_count > 0 else 1.0

    min_class = int(y.value_counts().min())
    n_splits = max(2, min(5, min_class))
    test_size = 0.2 if len(df) >= 25 else 0.25

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        ),
    }

    pipelines: dict[str, Pipeline] = {}
    best_name = None
    best_f1 = -1.0

    print(
        f"{'Model':20s} | {'CV F1':7s} | {'Test Acc':8s} | "
        f"{'Prec':6s} | {'Rec':6s} | {'F1':6s} | {'ROC-AUC':7s}"
    )
    print("-" * 83)

    for name, clf in models.items():
        pipe = Pipeline(
            steps=[
                ("prep", build_preprocessor(X_train)),
                ("clf", clf),
            ]
        )
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1", n_jobs=-1)
        pipe.fit(X_train, y_train)
        pipelines[name] = pipe

        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        auc = roc_auc_score(y_test, y_prob) if len(np.unique(y_test)) > 1 else float("nan")

        print(
            f"{name:20s} | {cv_scores.mean():7.4f} | {acc:8.4f} | "
            f"{prec:6.4f} | {rec:6.4f} | {f1:6.4f} | {auc:7.4f}"
        )

        if f1 > best_f1:
            best_f1 = f1
            best_name = name

    winner = pipelines[best_name]
    winner_pred = winner.predict(X_test)

    print(f"\nBest Model on Test F1: {best_name}")
    print("Confusion Matrix [rows=Actual (0=Stay, 1=Churn), cols=Predicted]:")
    print(confusion_matrix(y_test, winner_pred))
    print("\nClassification Report:")
    print(
        classification_report(
            y_test, winner_pred, target_names=["No Churn", "Churn"], zero_division=0
        )
    )

    print_top_features(winner, top_n=12)

    joblib.dump(winner, MODEL_PATH)
    print(f"\nSaved best pipeline to {MODEL_PATH.resolve()}")


if __name__ == "__main__":
    main()
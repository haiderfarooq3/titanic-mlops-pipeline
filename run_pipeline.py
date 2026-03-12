"""
Standalone pipeline runner — executes the full ML pipeline with MLflow tracking.
Simulates Airflow's XCom mechanism and runs all tasks in the correct order.
Usage:
    python3 run_pipeline.py --run 1
    python3 run_pipeline.py --run 2
    python3 run_pipeline.py --run 3
"""

import os
import sys
import argparse
import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "Titanic-Dataset.csv")
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
MLFLOW_TRACKING_URI = "http://127.0.0.1:5001"
EXPERIMENT_NAME = "Titanic_Survival_Prediction"

# Hyperparameter configurations for 3 runs
RUN_CONFIGS = {
    1: {"model_type": "random_forest", "n_estimators": 100, "max_depth": None, "random_state": 42},
    2: {"model_type": "random_forest", "n_estimators": 200, "max_depth": 10, "random_state": 42},
    3: {"model_type": "logistic_regression", "C": 1.0, "random_state": 42},
}


class XCom:
    """Simple XCom simulator."""
    _store = {}

    @classmethod
    def push(cls, key, value):
        cls._store[key] = value

    @classmethod
    def pull(cls, key):
        return cls._store.get(key)

    @classmethod
    def reset(cls):
        cls._store = {}


def data_ingestion():
    """Task 2: Load dataset, print shape, log missing values, push path."""
    print("\n" + "=" * 60)
    print("TASK 2: Data Ingestion")
    print("=" * 60)
    df = pd.read_csv(DATA_PATH)
    print(f"Dataset shape: {df.shape}")
    print("\nMissing values per column:")
    for col, count in df.isnull().sum().items():
        print(f"  {col}: {count}")
    XCom.push("data_path", DATA_PATH)
    return DATA_PATH


def data_validation():
    """Task 3: Check missing %, raise exception if >30%."""
    print("\n" + "=" * 60)
    print("TASK 3: Data Validation")
    print("=" * 60)
    data_path = XCom.pull("data_path")
    df = pd.read_csv(data_path)

    for col in ["Age", "Embarked"]:
        missing_pct = df[col].isnull().sum() / len(df) * 100
        print(f"Column '{col}' missing: {missing_pct:.2f}%")
        if missing_pct > 30:
            raise ValueError(f"Column '{col}' has {missing_pct:.2f}% missing — exceeds 30% threshold!")

    print("Data validation PASSED.")
    XCom.push("validated_data_path", data_path)


def handle_missing_values():
    """Task 4a: Impute missing values in Age and Embarked."""
    print("\n" + "=" * 60)
    print("TASK 4a: Handle Missing Values (parallel branch 1)")
    print("=" * 60)
    data_path = XCom.pull("validated_data_path")
    df = pd.read_csv(data_path)

    df["Age"].fillna(df["Age"].median(), inplace=True)
    df["Embarked"].fillna(df["Embarked"].mode()[0], inplace=True)

    print(f"After imputation — Age missing: {df['Age'].isnull().sum()}, "
          f"Embarked missing: {df['Embarked'].isnull().sum()}")

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    out_path = os.path.join(PROCESSED_DIR, "data_missing_handled.csv")
    df.to_csv(out_path, index=False)
    XCom.push("missing_handled_path", out_path)


def feature_engineering():
    """Task 4b: Create FamilySize and IsAlone features."""
    print("\n" + "=" * 60)
    print("TASK 4b: Feature Engineering (parallel branch 2)")
    print("=" * 60)
    data_path = XCom.pull("validated_data_path")
    df = pd.read_csv(data_path)

    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

    print(f"FamilySize range: {df['FamilySize'].min()} – {df['FamilySize'].max()}")
    print(f"IsAlone distribution:\n{df['IsAlone'].value_counts().to_string()}")

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    out_path = os.path.join(PROCESSED_DIR, "data_feature_engineered.csv")
    df.to_csv(out_path, index=False)
    XCom.push("feature_engineered_path", out_path)


def encode_and_clean():
    """Task 5: Encode categoricals, drop irrelevant columns."""
    print("\n" + "=" * 60)
    print("TASK 5: Encoding & Cleaning")
    print("=" * 60)
    df_main = pd.read_csv(XCom.pull("missing_handled_path"))
    df_feat = pd.read_csv(XCom.pull("feature_engineered_path"))

    df_main["FamilySize"] = df_feat["FamilySize"]
    df_main["IsAlone"] = df_feat["IsAlone"]

    df_main["Sex"] = df_main["Sex"].map({"male": 0, "female": 1})
    df_main["Embarked"] = df_main["Embarked"].map({"S": 0, "C": 1, "Q": 2})

    drop_cols = ["PassengerId", "Name", "Ticket", "Cabin"]
    df_main.drop(columns=drop_cols, inplace=True)

    print(f"Encoded dataset shape: {df_main.shape}")
    print(f"Columns: {list(df_main.columns)}")

    out_path = os.path.join(PROCESSED_DIR, "data_encoded.csv")
    df_main.to_csv(out_path, index=False)
    XCom.push("encoded_data_path", out_path)


def train_model(conf):
    """Task 6: Train model with MLflow logging."""
    print("\n" + "=" * 60)
    print("TASK 6: Model Training with MLflow")
    print("=" * 60)
    df = pd.read_csv(XCom.pull("encoded_data_path"))

    X = df.drop(columns=["Survived"])
    y = df["Survived"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model_type = conf.get("model_type", "random_forest")
    n_estimators = conf.get("n_estimators", 100)
    max_depth = conf.get("max_depth", None)
    random_state = conf.get("random_state", 42)

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run() as run:
        run_id = run.info.run_id

        if model_type == "logistic_regression":
            C_val = conf.get("C", 1.0)
            model = LogisticRegression(C=C_val, max_iter=1000, random_state=random_state)
            mlflow.log_param("model_type", "LogisticRegression")
            mlflow.log_param("C", C_val)
            mlflow.log_param("max_iter", 1000)
            print(f"Training LogisticRegression (C={C_val}, max_iter=1000)")
        else:
            model = RandomForestClassifier(
                n_estimators=n_estimators, max_depth=max_depth, random_state=random_state
            )
            mlflow.log_param("model_type", "RandomForestClassifier")
            mlflow.log_param("n_estimators", n_estimators)
            mlflow.log_param("max_depth", str(max_depth))
            print(f"Training RandomForestClassifier (n_estimators={n_estimators}, max_depth={max_depth})")

        mlflow.log_param("random_state", random_state)
        mlflow.log_param("train_size", len(X_train))
        mlflow.log_param("test_size", len(X_test))
        mlflow.log_param("dataset_size", len(df))

        model.fit(X_train, y_train)
        mlflow.sklearn.log_model(model, "model")
        print(f"Model trained. MLflow run_id: {run_id}")

    # Save test data
    test_df = X_test.copy()
    test_df["Survived"] = y_test.values
    test_path = os.path.join(PROCESSED_DIR, "test_data.csv")
    test_df.to_csv(test_path, index=False)

    XCom.push("run_id", run_id)
    XCom.push("test_data_path", test_path)
    return run_id


def evaluate_model():
    """Task 7: Evaluate model, log metrics to MLflow."""
    print("\n" + "=" * 60)
    print("TASK 7: Model Evaluation")
    print("=" * 60)
    run_id = XCom.pull("run_id")
    test_df = pd.read_csv(XCom.pull("test_data_path"))

    X_test = test_df.drop(columns=["Survived"])
    y_test = test_df["Survived"]

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    model = mlflow.sklearn.load_model(f"runs:/{run_id}/model")
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")

    with mlflow.start_run(run_id=run_id):
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        mlflow.log_metric("f1_score", f1)

    XCom.push("accuracy", accuracy)
    XCom.push("run_id", run_id)
    return accuracy


def branching_logic():
    """Task 8: Branch based on accuracy threshold."""
    print("\n" + "=" * 60)
    print("TASK 8: Branching Logic")
    print("=" * 60)
    accuracy = XCom.pull("accuracy")
    if accuracy >= 0.80:
        print(f"Accuracy {accuracy:.4f} >= 0.80 → REGISTER model")
        return "register_model"
    else:
        print(f"Accuracy {accuracy:.4f} < 0.80 → REJECT model")
        return "reject_model"


def register_model():
    """Task 9a: Register model in MLflow Model Registry."""
    print("\n" + "=" * 60)
    print("TASK 9: Model Registration")
    print("=" * 60)
    run_id = XCom.pull("run_id")
    accuracy = XCom.pull("accuracy")

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    model_uri = f"runs:/{run_id}/model"
    result = mlflow.register_model(model_uri, "TitanicSurvivalModel")
    print(f"Model registered successfully!")
    print(f"  Name: {result.name}")
    print(f"  Version: {result.version}")
    print(f"  Accuracy: {accuracy:.4f}")
    print(f"  Run ID: {run_id}")


def reject_model():
    """Task 9b: Log rejection."""
    print("\n" + "=" * 60)
    print("TASK 9: Model Rejection")
    print("=" * 60)
    run_id = XCom.pull("run_id")
    accuracy = XCom.pull("accuracy")

    print(f"Model REJECTED.")
    print(f"  Accuracy: {accuracy:.4f} (threshold: 0.80)")
    print(f"  Run ID: {run_id}")

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    with mlflow.start_run(run_id=run_id):
        mlflow.set_tag("model_status", "rejected")
        mlflow.set_tag("rejection_reason", f"Accuracy {accuracy:.4f} below 0.80 threshold")


def run_pipeline(run_number):
    """Execute the full pipeline for a given run configuration."""
    conf = RUN_CONFIGS[run_number]
    print(f"\n{'#' * 60}")
    print(f"# PIPELINE RUN {run_number}")
    print(f"# Config: {conf}")
    print(f"{'#' * 60}")

    XCom.reset()

    # Task 2
    data_ingestion()

    # Task 3
    data_validation()

    # Task 4 (parallel in Airflow, sequential here)
    handle_missing_values()
    feature_engineering()

    # Task 5
    encode_and_clean()

    # Task 6
    train_model(conf)

    # Task 7
    accuracy = evaluate_model()

    # Task 8
    branch = branching_logic()

    # Task 9
    if branch == "register_model":
        register_model()
    else:
        reject_model()

    print(f"\n{'=' * 60}")
    print(f"PIPELINE RUN {run_number} COMPLETE (accuracy={accuracy:.4f})")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Titanic ML Pipeline")
    parser.add_argument("--run", type=int, choices=[1, 2, 3], help="Run number (1-3)")
    parser.add_argument("--all", action="store_true", help="Run all 3 experiments")
    args = parser.parse_args()

    if args.all:
        for i in [1, 2, 3]:
            run_pipeline(i)
    elif args.run:
        run_pipeline(args.run)
    else:
        parser.print_help()

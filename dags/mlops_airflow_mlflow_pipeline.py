"""
MLOps Airflow + MLflow Pipeline: Titanic Survival Prediction
=============================================================
DAG Structure:
    data_ingestion -> data_validation -> [handle_missing_values, feature_engineering] (parallel)
        -> encode_and_clean -> train_model -> evaluate_model -> branching_logic
            -> register_model (if accuracy >= 0.80)
            -> reject_model  (if accuracy < 0.80)

Hyperparameters are passed via dag_run.conf:
    {"n_estimators": 100, "max_depth": null, "random_state": 42, "model_type": "random_forest"}
"""

from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator
from airflow.utils.dates import days_ago
from datetime import timedelta
import os

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "Titanic-Dataset.csv")
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
MLFLOW_TRACKING_URI = "http://127.0.0.1:5001"
EXPERIMENT_NAME = "Titanic_Survival_Prediction"

# ---------------------------------------------------------------------------
# Default args
# ---------------------------------------------------------------------------
default_args = {
    "owner": "airflow",
    "depends_on_past": False,
    "start_date": days_ago(1),
    "retries": 2,
    "retry_delay": timedelta(minutes=1),
}


# ===========================================================================
# Task 2 – Data Ingestion
# ===========================================================================
def data_ingestion(**kwargs):
    import pandas as pd

    df = pd.read_csv(DATA_PATH)
    print(f"Dataset shape: {df.shape}")
    print("Missing values per column:")
    missing = df.isnull().sum()
    for col, count in missing.items():
        print(f"  {col}: {count}")

    # Push dataset path via XCom
    kwargs["ti"].xcom_push(key="data_path", value=DATA_PATH)
    return DATA_PATH


# ===========================================================================
# Task 3 – Data Validation
# ===========================================================================
def data_validation(**kwargs):
    import pandas as pd

    data_path = kwargs["ti"].xcom_pull(task_ids="data_ingestion", key="data_path")
    df = pd.read_csv(data_path)

    columns_to_check = ["Age", "Embarked"]
    for col in columns_to_check:
        missing_pct = df[col].isnull().sum() / len(df) * 100
        print(f"Column '{col}' missing: {missing_pct:.2f}%")
        if missing_pct > 30:
            raise ValueError(
                f"Column '{col}' has {missing_pct:.2f}% missing values — exceeds 30% threshold!"
            )

    print("Data validation passed.")
    kwargs["ti"].xcom_push(key="validated_data_path", value=data_path)
    return data_path


# ===========================================================================
# Task 4a – Handle Missing Values (parallel)
# ===========================================================================
def handle_missing_values(**kwargs):
    import pandas as pd

    data_path = kwargs["ti"].xcom_pull(
        task_ids="data_validation", key="validated_data_path"
    )
    df = pd.read_csv(data_path)

    df["Age"].fillna(df["Age"].median(), inplace=True)
    df["Embarked"].fillna(df["Embarked"].mode()[0], inplace=True)

    print(f"After imputation — Age missing: {df['Age'].isnull().sum()}, "
          f"Embarked missing: {df['Embarked'].isnull().sum()}")

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    out_path = os.path.join(PROCESSED_DIR, "data_missing_handled.csv")
    df.to_csv(out_path, index=False)
    kwargs["ti"].xcom_push(key="missing_handled_path", value=out_path)
    return out_path


# ===========================================================================
# Task 4b – Feature Engineering (parallel)
# ===========================================================================
def feature_engineering(**kwargs):
    import pandas as pd

    data_path = kwargs["ti"].xcom_pull(
        task_ids="data_validation", key="validated_data_path"
    )
    df = pd.read_csv(data_path)

    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

    print(f"FamilySize range: {df['FamilySize'].min()} – {df['FamilySize'].max()}")
    print(f"IsAlone distribution:\n{df['IsAlone'].value_counts().to_string()}")

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    out_path = os.path.join(PROCESSED_DIR, "data_feature_engineered.csv")
    df.to_csv(out_path, index=False)
    kwargs["ti"].xcom_push(key="feature_engineered_path", value=out_path)
    return out_path


# ===========================================================================
# Task 5 – Encoding
# ===========================================================================
def encode_and_clean(**kwargs):
    import pandas as pd

    missing_path = kwargs["ti"].xcom_pull(
        task_ids="handle_missing_values", key="missing_handled_path"
    )
    feature_path = kwargs["ti"].xcom_pull(
        task_ids="feature_engineering", key="feature_engineered_path"
    )

    df_main = pd.read_csv(missing_path)
    df_feat = pd.read_csv(feature_path)

    # Merge new features from parallel branch
    df_main["FamilySize"] = df_feat["FamilySize"]
    df_main["IsAlone"] = df_feat["IsAlone"]

    # Encode categorical variables
    df_main["Sex"] = df_main["Sex"].map({"male": 0, "female": 1})
    df_main["Embarked"] = df_main["Embarked"].map({"S": 0, "C": 1, "Q": 2})

    # Drop irrelevant columns
    drop_cols = ["PassengerId", "Name", "Ticket", "Cabin"]
    df_main.drop(columns=drop_cols, inplace=True)

    print(f"Encoded dataset shape: {df_main.shape}")
    print(f"Columns: {list(df_main.columns)}")

    out_path = os.path.join(PROCESSED_DIR, "data_encoded.csv")
    df_main.to_csv(out_path, index=False)
    kwargs["ti"].xcom_push(key="encoded_data_path", value=out_path)
    return out_path


# ===========================================================================
# Task 6 – Model Training with MLflow
# ===========================================================================
def train_model(**kwargs):
    import pandas as pd
    import mlflow
    import mlflow.sklearn
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split

    encoded_path = kwargs["ti"].xcom_pull(
        task_ids="encode_and_clean", key="encoded_data_path"
    )
    df = pd.read_csv(encoded_path)

    X = df.drop(columns=["Survived"])
    y = df["Survived"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Get hyperparameters from DAG run config
    conf = kwargs.get("dag_run").conf if kwargs.get("dag_run") else {}
    if not conf:
        conf = {}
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
        else:
            model = RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                random_state=random_state,
            )
            mlflow.log_param("model_type", "RandomForestClassifier")
            mlflow.log_param("n_estimators", n_estimators)
            mlflow.log_param("max_depth", str(max_depth))

        mlflow.log_param("random_state", random_state)
        mlflow.log_param("train_size", len(X_train))
        mlflow.log_param("test_size", len(X_test))
        mlflow.log_param("dataset_size", len(df))

        model.fit(X_train, y_train)
        mlflow.sklearn.log_model(model, "model")
        print(f"Model trained. MLflow run_id: {run_id}")

    # Save test data for evaluation
    test_df = X_test.copy()
    test_df["Survived"] = y_test.values
    test_path = os.path.join(PROCESSED_DIR, "test_data.csv")
    test_df.to_csv(test_path, index=False)

    kwargs["ti"].xcom_push(key="run_id", value=run_id)
    kwargs["ti"].xcom_push(key="test_data_path", value=test_path)
    return run_id


# ===========================================================================
# Task 7 – Model Evaluation
# ===========================================================================
def evaluate_model(**kwargs):
    import pandas as pd
    import mlflow
    import mlflow.sklearn
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

    run_id = kwargs["ti"].xcom_pull(task_ids="train_model", key="run_id")
    test_path = kwargs["ti"].xcom_pull(task_ids="train_model", key="test_data_path")

    test_df = pd.read_csv(test_path)
    X_test = test_df.drop(columns=["Survived"])
    y_test = test_df["Survived"]

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    model_uri = f"runs:/{run_id}/model"
    model = mlflow.sklearn.load_model(model_uri)
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")

    # Log metrics to the same MLflow run
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        mlflow.log_metric("f1_score", f1)

    kwargs["ti"].xcom_push(key="accuracy", value=accuracy)
    kwargs["ti"].xcom_push(key="run_id", value=run_id)
    return accuracy


# ===========================================================================
# Task 8 – Branching Logic
# ===========================================================================
def branching_logic(**kwargs):
    accuracy = kwargs["ti"].xcom_pull(task_ids="evaluate_model", key="accuracy")
    print(f"Accuracy for branching decision: {accuracy:.4f}")

    if accuracy >= 0.80:
        print("Accuracy >= 0.80 → Proceeding to register model.")
        return "register_model"
    else:
        print("Accuracy < 0.80 → Rejecting model.")
        return "reject_model"


# ===========================================================================
# Task 9a – Model Registration
# ===========================================================================
def register_model(**kwargs):
    import mlflow

    run_id = kwargs["ti"].xcom_pull(task_ids="evaluate_model", key="run_id")
    accuracy = kwargs["ti"].xcom_pull(task_ids="evaluate_model", key="accuracy")

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    model_uri = f"runs:/{run_id}/model"

    result = mlflow.register_model(model_uri, "TitanicSurvivalModel")
    print(f"Model registered successfully!")
    print(f"  Name: {result.name}")
    print(f"  Version: {result.version}")
    print(f"  Accuracy: {accuracy:.4f}")
    print(f"  Run ID: {run_id}")


# ===========================================================================
# Task 9b – Reject Model
# ===========================================================================
def reject_model(**kwargs):
    import mlflow

    run_id = kwargs["ti"].xcom_pull(task_ids="evaluate_model", key="run_id")
    accuracy = kwargs["ti"].xcom_pull(task_ids="evaluate_model", key="accuracy")

    print(f"Model REJECTED.")
    print(f"  Accuracy: {accuracy:.4f} (threshold: 0.80)")
    print(f"  Run ID: {run_id}")

    # Tag the MLflow run as rejected
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    with mlflow.start_run(run_id=run_id):
        mlflow.set_tag("model_status", "rejected")
        mlflow.set_tag("rejection_reason", f"Accuracy {accuracy:.4f} below 0.80 threshold")


# ===========================================================================
# DAG Definition
# ===========================================================================
with DAG(
    dag_id="mlops_airflow_mlflow_pipeline",
    default_args=default_args,
    description="Titanic Survival Prediction — Airflow + MLflow Pipeline",
    schedule_interval=None,
    catchup=False,
    tags=["mlops", "titanic", "mlflow"],
) as dag:

    t_ingest = PythonOperator(
        task_id="data_ingestion",
        python_callable=data_ingestion,
    )

    t_validate = PythonOperator(
        task_id="data_validation",
        python_callable=data_validation,
        retries=2,
        retry_delay=timedelta(minutes=1),
    )

    t_missing = PythonOperator(
        task_id="handle_missing_values",
        python_callable=handle_missing_values,
    )

    t_feature = PythonOperator(
        task_id="feature_engineering",
        python_callable=feature_engineering,
    )

    t_encode = PythonOperator(
        task_id="encode_and_clean",
        python_callable=encode_and_clean,
    )

    t_train = PythonOperator(
        task_id="train_model",
        python_callable=train_model,
    )

    t_evaluate = PythonOperator(
        task_id="evaluate_model",
        python_callable=evaluate_model,
    )

    t_branch = BranchPythonOperator(
        task_id="branching_logic",
        python_callable=branching_logic,
    )

    t_register = PythonOperator(
        task_id="register_model",
        python_callable=register_model,
    )

    t_reject = PythonOperator(
        task_id="reject_model",
        python_callable=reject_model,
    )

    # -----------------------------------------------------------------------
    # Task Dependencies
    # -----------------------------------------------------------------------
    # Linear: ingest -> validate
    t_ingest >> t_validate

    # Parallel fork: validate -> [handle_missing_values, feature_engineering]
    t_validate >> [t_missing, t_feature]

    # Parallel join: both parallel tasks -> encode
    [t_missing, t_feature] >> t_encode

    # Linear: encode -> train -> evaluate -> branch
    t_encode >> t_train >> t_evaluate >> t_branch

    # Branch: register OR reject
    t_branch >> [t_register, t_reject]

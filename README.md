# Assignment 02 — MLOps Pipeline with Airflow & MLflow

**Student:** i221943
**Course:** MLOps

## Overview

End-to-end ML pipeline that predicts Titanic survival using Apache Airflow for orchestration and MLflow for experiment tracking and model registry.

## DAG Structure

```
data_ingestion
      │
data_validation  (retries=2, raises exception if missing > 30%)
      │
  ┌───┴───┐
  │       │
handle_   feature_
missing   engineering
values
  │       │
  └───┬───┘
      │
encode_and_clean
      │
  train_model  (MLflow: log params + model)
      │
evaluate_model (MLflow: log metrics)
      │
branching_logic (BranchPythonOperator)
      │
  ┌───┴───┐
  │       │
register  reject
_model    _model
```

**Dependencies:**
- `data_ingestion → data_validation`: Validation depends on ingested data.
- `data_validation → [handle_missing_values, feature_engineering]`: Parallel fork after validation.
- `[handle_missing_values, feature_engineering] → encode_and_clean`: Parallel join — merges imputed data with engineered features.
- `encode_and_clean → train_model → evaluate_model → branching_logic`: Sequential ML pipeline.
- `branching_logic → register_model / reject_model`: If accuracy ≥ 0.80 → register; else → reject.

## Prerequisites

- Python 3.9+
- pip

## Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Initialize Airflow
export AIRFLOW_HOME=~/airflow
airflow db migrate

# 3. Create admin user
airflow users create \
  --username admin --password admin \
  --firstname Admin --lastname User \
  --role Admin --email admin@example.com

# 4. Copy DAG to Airflow dags folder
cp dags/mlops_airflow_mlflow_pipeline.py $AIRFLOW_HOME/dags/

# 5. Copy data folder (update DATA_PATH in DAG if needed)
cp -r data/ $AIRFLOW_HOME/data/

# 6. Start MLflow server (separate terminal)
mlflow server --host 127.0.0.1 --port 5001

# 7. Start Airflow (separate terminals)
airflow webserver --port 8080
airflow scheduler
```

## Running the Pipeline

Trigger the DAG 3 times with different hyperparameters:

**Run 1 — Random Forest (100 trees, no depth limit):**
```bash
airflow dags trigger mlops_airflow_mlflow_pipeline \
  --conf '{"model_type": "random_forest", "n_estimators": 100, "max_depth": null, "random_state": 42}'
```

**Run 2 — Random Forest (200 trees, max_depth=10):**
```bash
airflow dags trigger mlops_airflow_mlflow_pipeline \
  --conf '{"model_type": "random_forest", "n_estimators": 200, "max_depth": 10, "random_state": 42}'
```

**Run 3 — Logistic Regression (C=1.0):**
```bash
airflow dags trigger mlops_airflow_mlflow_pipeline \
  --conf '{"model_type": "logistic_regression", "C": 1.0, "random_state": 42}'
```

Or trigger from the Airflow UI at http://localhost:8080 with the JSON configs above.

## Viewing Results

- **Airflow UI:** http://localhost:8080 — DAG Graph view, task logs, XCom values
- **MLflow UI:** http://127.0.0.1:5001 — Experiment runs, metrics comparison, model registry

## Demonstrating Retry Behavior (Task 3)

To demonstrate retry on validation failure, temporarily modify the Titanic CSV to have >30% missing `Age` values, then trigger the DAG. The `data_validation` task will fail and retry twice (as configured in `default_args`).

## Project Structure

```
├── dags/
│   └── mlops_airflow_mlflow_pipeline.py   # Airflow DAG
├── data/
│   └── Titanic-Dataset.csv                # Dataset
├── run_pipeline.py                         # Standalone pipeline runner
├── start_mlflow.py                         # MLflow server launcher (waitress)
├── requirements.txt                        # Dependencies
├── screenshots/                            # UI screenshots
└── README.md                               # This file
```

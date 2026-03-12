# Technical Report: End-to-End ML Pipeline for Titanic Survival Prediction

**Course:** MLOps
**Student ID:** i221943
**Assignment:** 02 -- Airflow + MLflow Pipeline

---

## 1. Architecture Explanation: Airflow and MLflow Interaction

This project implements a complete machine learning pipeline for Titanic survival prediction, orchestrated by **Apache Airflow** and tracked by **MLflow**. The two systems serve complementary roles: Airflow manages *when* and *in what order* tasks execute, while MLflow manages *what* each experiment produces and whether its artifacts are worth promoting to production.

### 1.1 Airflow's Role -- Workflow Orchestration

Airflow represents the pipeline as a Directed Acyclic Graph (DAG) named `mlops_airflow_mlflow_pipeline`. Each stage of the ML lifecycle -- ingestion, validation, preprocessing, training, evaluation, and deployment gating -- is encoded as an individual task using `PythonOperator` or `BranchPythonOperator`. Airflow's scheduler handles dependency resolution, parallel execution of independent tasks, automatic retries on failure, and centralized logging. The Airflow webserver runs on **port 8080** and provides a visual interface for monitoring DAG runs, inspecting task logs, and manually triggering runs with custom configuration payloads.

Inter-task communication is handled through Airflow's **XCom** (cross-communication) mechanism. Rather than passing raw DataFrames between tasks -- which would be prohibitively large for XCom's metadata store -- each task writes its output to a CSV file in the `data/processed/` directory and pushes the *file path* as a lightweight string via `xcom_push`. Downstream tasks retrieve these paths with `xcom_pull` and load the data independently. This pattern keeps XCom lean while allowing tasks to share arbitrarily large intermediate datasets.

### 1.2 MLflow's Role -- Experiment Tracking and Model Registry

MLflow enters the pipeline at the `train_model` task. When training begins, the task calls `mlflow.start_run()` to open a new tracking run under the experiment `Titanic_Survival_Prediction`. Inside this run context, the task logs all hyperparameters (`model_type`, `n_estimators`, `max_depth`, `random_state`, `C`, etc.) via `mlflow.log_param()` and serializes the trained scikit-learn model as an artifact with `mlflow.sklearn.log_model()`. The resulting `run_id` is pushed to XCom so that downstream tasks can reference the same run.

The `evaluate_model` task reopens the *same* MLflow run using `mlflow.start_run(run_id=run_id)` and logs the computed metrics -- accuracy, precision, recall, and F1-score -- with `mlflow.log_metric()`. This ensures that hyperparameters and evaluation metrics are co-located under a single run, enabling side-by-side comparison in the MLflow UI.

Finally, the `register_model` task calls `mlflow.register_model()` to promote an approved model into the **MLflow Model Registry** under the name `TitanicSurvivalModel`. Each successful registration increments the model version automatically. Rejected models are tagged in MLflow with `model_status: rejected` and a human-readable rejection reason, preserving a full audit trail.

The MLflow tracking server runs on **port 5001** using a SQLite backend (`mlflow.db`) and a local artifact store (`mlruns/`). It is launched via a Waitress WSGI server (avoiding macOS-specific forking issues with the default Gunicorn server).

### 1.3 Data Flow Summary

```
Airflow Scheduler
    |
    v
[data_ingestion] --XCom(path)--> [data_validation] --XCom(path)--> [parallel tasks]
                                                                        |
                                                        [handle_missing_values]  [feature_engineering]
                                                                \              /
                                                                 v            v
                                                            [encode_and_clean]
                                                                    |
                                                                    v
                                                    [train_model] ----MLflow----> log params + model artifact
                                                                    |
                                                                    v
                                                    [evaluate_model] --MLflow--> log metrics (same run)
                                                                    |
                                                                    v
                                                    [branching_logic]
                                                        /              \
                                                       v                v
                                            [register_model]    [reject_model]
                                            (MLflow Registry)   (MLflow tag)
```

---

## 2. DAG Structure and Task Dependencies

### 2.1 Task Inventory

The DAG comprises **10 tasks**, each implemented as a Python callable wrapped in an Airflow operator:

| Task ID                  | Operator Type            | Purpose                                                  |
|--------------------------|--------------------------|----------------------------------------------------------|
| `data_ingestion`         | `PythonOperator`         | Load raw CSV, log shape and missing value counts         |
| `data_validation`        | `PythonOperator`         | Assert missing-value percentages are within thresholds   |
| `handle_missing_values`  | `PythonOperator`         | Impute Age (median) and Embarked (mode)                  |
| `feature_engineering`    | `PythonOperator`         | Create FamilySize and IsAlone derived features           |
| `encode_and_clean`       | `PythonOperator`         | Merge parallel outputs, encode categoricals, drop columns|
| `train_model`            | `PythonOperator`         | Train classifier, log params and model to MLflow         |
| `evaluate_model`         | `PythonOperator`         | Compute metrics on held-out test set, log to MLflow      |
| `branching_logic`        | `BranchPythonOperator`   | Route to register or reject based on accuracy threshold  |
| `register_model`         | `PythonOperator`         | Register approved model in MLflow Model Registry         |
| `reject_model`           | `PythonOperator`         | Tag rejected model in MLflow with rejection metadata     |

### 2.2 Dependency Graph

```
data_ingestion
      |
      v
data_validation
      |
      +------------------+
      |                  |
      v                  v
handle_missing_values  feature_engineering     <-- PARALLEL EXECUTION
      |                  |
      +------------------+
      |
      v
encode_and_clean
      |
      v
train_model
      |
      v
evaluate_model
      |
      v
branching_logic
      |
      +---------------+
      |               |
      v               v
register_model   reject_model                  <-- CONDITIONAL BRANCH
```

### 2.3 Parallelism

After `data_validation` completes, Airflow schedules `handle_missing_values` and `feature_engineering` concurrently. These two tasks operate on the same validated input but produce independent outputs: one handles imputation, the other creates derived features. The `encode_and_clean` task waits for *both* to finish (a fan-in join) before merging their results into a single encoded DataFrame. This parallel fork-join pattern reduces total pipeline latency because the two preprocessing steps can run on separate worker slots simultaneously.

### 2.4 Conditional Branching

The `branching_logic` task uses Airflow's `BranchPythonOperator`, which returns the `task_id` of the next task to execute. If the evaluated accuracy is greater than or equal to **0.80**, it returns `"register_model"`; otherwise, it returns `"reject_model"`. Airflow automatically marks the non-selected branch task as *skipped*, ensuring exactly one of the two terminal tasks runs per DAG execution. This implements a quality gate directly within the orchestration layer, preventing subpar models from entering the registry.

### 2.5 Acyclicity

The dependency graph contains no cycles. Every edge points strictly downstream, satisfying the DAG constraint. This guarantees that Airflow can compute a valid topological execution order and that the pipeline will always terminate.

---

## 3. Experiment Comparison Analysis

Three pipeline runs were executed with different model configurations to evaluate the effect of algorithm choice and hyperparameter tuning on predictive performance.

### 3.1 Configuration Summary

| Run | Model                       | Key Hyperparameters                    |
|-----|-----------------------------|----------------------------------------|
| 1   | RandomForestClassifier      | n_estimators=100, max_depth=None       |
| 2   | RandomForestClassifier      | n_estimators=200, max_depth=10         |
| 3   | LogisticRegression          | C=1.0, max_iter=1000                   |

All runs used `random_state=42`, an 80/20 train-test split, and the same preprocessed feature set (Pclass, Sex, Age, SibSp, Parch, Fare, Embarked, FamilySize, IsAlone).

### 3.2 Results

| Metric    | Run 1 (RF-100) | Run 2 (RF-200, depth=10) | Run 3 (LR) |
|-----------|:--------------:|:------------------------:|:-----------:|
| Accuracy  | 0.8212         | **0.8268**               | 0.7989      |
| Precision | 0.7917         | **0.8209**               | 0.7794      |
| Recall    | **0.7703**     | 0.7432                   | 0.7162      |
| F1-Score  | **0.7808**     | 0.7801                   | 0.7465      |
| Outcome   | REGISTERED (v1)| REGISTERED (v2)          | REJECTED    |

### 3.3 Analysis

**Run 2 is the best model overall.** It achieved the highest accuracy (0.8268) and precision (0.8209), meaning it produced the fewest false positives among the three configurations. The constrained tree depth of 10 acted as a regularizer, preventing the individual decision trees from memorizing noise in the training data. Despite having twice as many estimators as Run 1, the depth cap kept inference-time complexity manageable.

**Run 1** had marginally higher recall (0.7703 vs. 0.7432) and a slightly higher F1-score (0.7808 vs. 0.7801) than Run 2. The unconstrained depth allowed trees to capture more granular patterns, which helped identify more true positives at the cost of additional false positives (lower precision). In a scenario where recall is prioritized -- for example, flagging all potentially at-risk passengers -- Run 1 could be preferred.

**Run 3 (Logistic Regression)** fell below the 0.80 accuracy threshold and was automatically rejected by the branching logic. As a linear model, it cannot capture the non-linear interactions between features (e.g., the interaction between passenger class and fare) that tree-based models handle naturally. Its lower performance across all four metrics confirms that the Titanic dataset benefits from non-linear modeling.

All metrics were logged to MLflow under the `Titanic_Survival_Prediction` experiment, enabling side-by-side comparison through the MLflow UI at `http://127.0.0.1:5001`.

---

## 4. Failure Handling and Retry Mechanism

### 4.1 Retry Configuration

The `data_validation` task is configured with explicit retry behavior:

```python
t_validate = PythonOperator(
    task_id="data_validation",
    python_callable=data_validation,
    retries=2,
    retry_delay=timedelta(minutes=1),
)
```

Additionally, the DAG's `default_args` specify `retries=2` and `retry_delay=timedelta(minutes=1)` for all tasks. This means every task in the pipeline will be retried up to two times with a one-minute delay between attempts if it raises an unhandled exception.

### 4.2 Validation Logic

The `data_validation` task checks two columns -- `Age` and `Embarked` -- for excessive missing values. For each column, it computes the percentage of null entries relative to the total row count. If either column exceeds the **30% missing threshold**, the task raises a `ValueError`:

```
ValueError: Column 'Age' has 45.00% missing values -- exceeds 30% threshold!
```

When this exception propagates to Airflow, the scheduler marks the task instance as `FAILED` and schedules a retry after the configured delay. If the task fails on all retry attempts (original + 2 retries = 3 total attempts), it is marked as permanently failed, and all downstream tasks are skipped.

### 4.3 Behavior on the Standard Titanic Dataset

In the standard Kaggle Titanic dataset (891 rows), the missing-value percentages are:

- **Age:** 177 missing out of 891 = **19.87%** -- well below 30%, passes validation
- **Embarked:** 2 missing out of 891 = **0.22%** -- negligible, passes validation

Under normal conditions, the validation task succeeds on its first attempt and no retries are triggered.

### 4.4 Demonstrating Failure

To trigger the retry mechanism for demonstration purposes, one can corrupt the input CSV by setting more than 30% of the `Age` values to null. For example, setting 300 of the 891 Age values to NaN (33.7%) would cause the validation task to raise a `ValueError` on each attempt, ultimately failing after three tries and halting the pipeline. This scenario validates that the retry mechanism and downstream task-skipping behavior work as designed.

---

## 5. Reflection: Production Deployment Considerations

### 5.1 Scaling the Executor

The current pipeline uses Airflow's default `SequentialExecutor`, which is suitable for development but executes tasks one at a time in a single process. For production workloads:

- **CeleryExecutor** distributes tasks across a pool of worker processes coordinated by a message broker (Redis or RabbitMQ). This enables true horizontal scaling -- parallel tasks like `handle_missing_values` and `feature_engineering` would execute on separate workers simultaneously.
- **KubernetesExecutor** launches each task in an isolated Kubernetes pod, providing per-task resource limits, automatic pod cleanup, and dynamic scaling based on queue depth. This is the preferred executor for cloud-native deployments where resource isolation and elastic scaling are critical.

### 5.2 CI/CD for DAGs

DAG files should be version-controlled in Git and deployed through a CI/CD pipeline. A typical workflow includes:

- **Linting and static analysis** (e.g., `pylint`, `ruff`) to catch syntax errors before deployment.
- **Unit tests** for individual task callables using `pytest`, with mocked XCom and MLflow interactions.
- **DAG integrity tests** that import each DAG file and verify it parses without errors, has no import-time side effects, and contains no cyclic dependencies.
- **Staged deployment** -- push DAG changes to a staging Airflow instance first, run a canary execution, then promote to production.

### 5.3 Data Drift Monitoring

In production, the statistical properties of incoming data may shift over time (data drift), causing model performance to degrade silently. Mitigation strategies include:

- Computing distributional statistics (mean, variance, KL divergence) on each incoming batch and comparing them to a reference distribution captured during training.
- Integrating tools such as **Evidently AI** or **Great Expectations** into the `data_validation` task to generate drift reports automatically.
- Setting up Airflow alerts (email, Slack, PagerDuty) when drift metrics exceed predefined thresholds, triggering automatic retraining pipelines.

### 5.4 Model Versioning and Promotion Strategy

The MLflow Model Registry already provides basic versioning (v1, v2, etc.). A production-grade strategy would extend this with stage transitions:

- **Staging:** newly registered models undergo shadow testing against live traffic.
- **Production:** models that pass shadow testing are promoted and begin serving predictions.
- **Archived:** superseded models are archived but retained for rollback.

Transition between stages can be automated by a dedicated Airflow DAG that runs A/B tests or champion-challenger comparisons and promotes the winner.

### 5.5 Monitoring and Observability

Production ML systems require monitoring at multiple levels:

- **Infrastructure metrics** (CPU, memory, disk, network) collected by **Prometheus** and visualized in **Grafana** dashboards.
- **Application metrics** such as prediction latency, throughput, and error rates, exposed as Prometheus counters/histograms from the serving layer.
- **Model performance metrics** (accuracy, drift scores) computed periodically on labeled feedback data and logged back to MLflow or a dedicated monitoring service.
- **Airflow-level alerts** for task failures, SLA misses, and DAG run timeouts.

### 5.6 Security Considerations

- **Secrets management:** Database credentials, API keys, and MLflow tracking URIs should never be hardcoded. Use Airflow's built-in **Connections** and **Variables** (backed by an encrypted metadata database) or external secret backends such as **HashiCorp Vault** or **AWS Secrets Manager**.
- **Network isolation:** The MLflow tracking server and Airflow webserver should sit behind a reverse proxy (e.g., Nginx) with TLS termination. Access should be restricted via authentication (OAuth2, LDAP) and network-level controls (security groups, VPC peering).
- **Least-privilege IAM:** Worker processes should use service accounts with minimal permissions -- read-only access to the data lake, write access only to the artifact store and model registry.

### 5.7 Containerization

Packaging the pipeline with **Docker** ensures reproducibility across environments:

- A `Dockerfile` defines the Python runtime, system dependencies, and pip packages (from `requirements.txt`).
- **Docker Compose** can orchestrate multi-container setups: Airflow webserver, scheduler, worker(s), PostgreSQL metadata database, Redis broker, and the MLflow tracking server -- all in a single `docker-compose.yml`.
- For Kubernetes deployments, Helm charts (e.g., the official Apache Airflow Helm chart) provide production-ready templates with configurable executor types, autoscaling policies, and persistent volume claims for logs and DAG storage.

---

## References

- Apache Airflow Documentation: https://airflow.apache.org/docs/
- MLflow Documentation: https://mlflow.org/docs/latest/index.html
- Kaggle Titanic Dataset: https://www.kaggle.com/datasets/yasserh/titanic-dataset/data
- scikit-learn User Guide: https://scikit-learn.org/stable/user_guide.html

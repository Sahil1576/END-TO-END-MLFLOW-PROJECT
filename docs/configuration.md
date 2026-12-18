# Configuration

## `config/config.yaml`

The YAML file controls local data paths, artifact paths, model parameters and evaluation output locations.

### Model section

Contains the XGBoost parameters and SMOTE sampling strategy. The current values are documented in [Pipeline and Data](pipeline-and-data.md).

### Data ingestion

- `data_path`: raw CSV input path.
- `save_data_path`: combined dataset output path.

### Data validation

- `load_data_path`: ingested dataset path.
- `validation_report_path`: JSON report output path.

### Data transformation

- `test_size`: test split fraction (currently `0.2`).
- `validation_report_path`: report consumed by transformation.
- `load_data_path`: ingested dataset path.
- `preprocessor_path`: serialized fitted preprocessor.
- `feature_names`: serialized transformed feature names.
- `X_train_data_path`, `y_train_data_path`, `X_test_data_path`, `y_test_data_path`: processed split outputs.

### Model training

Contains processed training input paths and the saved pipeline/preprocessor paths.

### Model evaluation

Contains train/test inputs, model and preprocessor paths, and output paths for the evaluation report, classification report, confusion matrix, ROC curve and feature importance.

### Model registry

Contains the test data, feature-name, model-pipeline and evaluation-report paths used by registration.

Paths are currently relative to the project working directory. Run the application from the repository root or make path resolution absolute before changing the working directory in another execution environment.

## Environment variables

The code reads database values through `database/db_connection.py`:

```dotenv
DB_HOST=localhost
DB_PORT=5432
DB_NAME=churn_db
DB_USER=postgres
DB_PASSWORD=change_me
```

MLflow evaluation and registration read:

```dotenv
TRACKING_URI=http://127.0.0.1:5000
```

The Docker Compose file sets `MLFLOW_TRACKING_URI` for the API container, but the Python evaluation and registration code reads `TRACKING_URI`. Align these names. In Compose, the internal MLflow address should use `http://mlflow:5000`.

## Local vs container hostnames

| Execution context | PostgreSQL host | MLflow host |
|---|---|---|
| Python process on host | `localhost` (if ports are published) | `localhost` (if published) |
| API container | `postgres` | `mlflow` |

Never use `localhost` inside one container to reach another container.

## Secrets

- Keep `.env` out of Git.
- Use GitHub Actions variables for non-secret deployment configuration.
- Use GitHub Actions secrets or OIDC-based identity for sensitive credentials.
- Prefer EC2 instance roles and IAM roles over long-lived AWS access keys.

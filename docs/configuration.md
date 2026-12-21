# Configuration

## `config/config.yaml`

The YAML file controls local data paths, artifact paths, model parameters and evaluation output locations.

### Model section

Contains the XGBoost parameters and the SMOTE sampling strategy. The current values are in [Pipeline and Data](pipeline-and-data.md).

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

Contains the processed training input paths and the saved pipeline and preprocessor paths.

### Model evaluation

Contains train/test inputs, model and preprocessor paths, and output paths for the evaluation report, classification report, confusion matrix, ROC curve and feature importance.

### Model registry

Contains the test data, feature-name, model-pipeline and evaluation-report paths used by registration.

Paths are relative to the project working directory. Run the application from the repository root. Inside the Docker image the working directory is `/app`.

## Environment variables

### Application (`.env`)

The code reads database values in `database/db_connection.py`:

```dotenv
DB_HOST=localhost
DB_PORT=5432
DB_NAME=churn_db
DB_USER=postgres
DB_PASSWORD=change_me
```

The MLflow evaluation and registration code reads the tracking URL from:

```dotenv
TRACKING_URI=http://127.0.0.1:5000
```

### Docker Compose

Compose reads the same `.env` file to fill in `docker-compose.yml`:

```dotenv
DB_NAME=churn_db
DB_USER=postgres
DB_PASSWORD=change_me
DOCKERHUB_USERNAME=your_dockerhub_username
```

| Variable | Used for |
|---|---|
| `DB_NAME`, `DB_USER`, `DB_PASSWORD` | Creating the PostgreSQL database and user, and connecting the API and MLflow to it |
| `DOCKERHUB_USERNAME` | Image names (`<username>/churn-signal-api` and so on) |

Use a password without special characters, because it is placed inside the MLflow database URL.

The `api` service overrides the connection hosts for the container network:

| Variable | Value in the container |
|---|---|
| `DB_HOST` | `postgres` |
| `DB_PORT` | `5432` |
| `TRACKING_URI` | `http://mlflow:5000` |
| `MLFLOW_TRACKING_URI` | `http://mlflow:5000` |

`TRACKING_URI` is the name the Python code reads. Setting `MLFLOW_TRACKING_URI` as well is harmless and keeps standard MLflow tooling consistent. The values in `environment:` take priority over the `.env` file, so a local `.env` with `localhost` addresses does not break the containers.

## Local vs container hostnames

| Execution context | PostgreSQL host | MLflow host |
|---|---|---|
| Python process on your machine | `localhost` (port `5433` if you use the Compose database) | `localhost` |
| API container | `postgres` | `mlflow` |

Never use `localhost` inside one container to reach another container.

## Secrets

- Keep `.env` out of Git and commit only `.env.example`.
- Store the Docker Hub token only in GitHub Actions secrets (`DOCKERHUB_USERNAME`, `DOCKERHUB_TOKEN`).
- Never put passwords or tokens in `config.yaml`, Dockerfiles or Compose files.
# System Architecture

## Purpose

Churn Signal is a telecom customer churn prediction application with a repeatable ML pipeline, MLflow tracking and registration, a FastAPI service, a PostgreSQL prediction store, and a browser dashboard.

## Logical architecture

```mermaid
flowchart TD
    CSV[Telco churn CSV] --> ING[Data Ingestion]
    PG[(PostgreSQL prediction history)] --> ING
    ING --> VALID[Data Validation]
    VALID --> REPORT[Validation JSON]
    ING --> TRANSFORM[Data Transformation]
    REPORT --> TRANSFORM
    TRANSFORM --> SPLIT[Train/Test Split]
    SPLIT --> PREP[Preprocessing]
    PREP --> TRAIN[XGBoost + SMOTE]
    TRAIN --> EVAL[Model Evaluation]
    EVAL --> TRACK[MLflow Tracking]
    EVAL --> REGISTER[Model Registry decision]
    TRACK --> REGISTER
    REGISTER --> PRED[Prediction module]
    PRED --> API[FastAPI]
    API --> PG
    API --> UI[Dashboard]
```

## Runtime architecture

The checked-in Compose configuration defines three services:

| Service | Image/build source | Responsibility | Published port |
|---|---|---|---|
| `postgres` | `postgres:16-alpine` | Stores prediction records | Host `5433` → container `5432` |
| `mlflow` | Application image, alternate command | MLflow tracking server | `5000` |
| `api` | Application image, Dockerfile command | FastAPI, training orchestration and prediction | `8000` |

The API connects to PostgreSQL using the Compose service DNS name `postgres`. It is configured with an MLflow tracking URL using the service name `mlflow`. Within a Compose network, service names are used instead of `localhost` to reach other containers.

## Persistent state

The Compose file declares named volumes:

- `pgdata`: PostgreSQL data directory.
- `mlflow_data`: MLflow SQLite backend and artifact directory.
- `processed_data`: generated train/test data.
- `artifacts`: model, preprocessing and evaluation artifacts.
- `app_logs`: application logs.

Named volumes survive normal container recreation. `docker compose down -v` removes the named volumes and therefore deletes their stored data.

## Important implementation boundaries

- The FastAPI `/train` endpoint runs the complete pipeline synchronously within the API process and uses a process-local lock to prevent concurrent training requests in that process.
- The prediction module loads the persisted pipeline and preprocessor from configured artifact paths.
- The API's model-health endpoint reads local evaluation files and encodes image files as base64.
- The current dashboard-serving code expects `frontend/`, while the supplied archive has its HTML/CSS/JS under `templates/`. Align this before expecting `/app/` to work.
- The current Compose and workflow files need production alignment before AWS deployment. See [AWS Deployment](aws-deployment.md).

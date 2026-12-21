# System Architecture

## Purpose

Churn Signal is a telecom customer churn prediction application with a repeatable ML pipeline, MLflow tracking and registration, a FastAPI service, a PostgreSQL prediction store and a browser dashboard.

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

Docker Compose defines four services:

| Service | Image / build source | Responsibility | Published port |
|---|---|---|---|
| `postgres` | `postgres:16-alpine` | Two databases: `churn_db` (predictions) and `mlflow_db` (MLflow metadata) | Host `5433` to container `5432` |
| `mlflow` | `mlflow/Dockerfile` | MLflow tracking server and model registry | `5000` |
| `api` | `api/Dockerfile` | FastAPI, training orchestration and prediction | `8000` |
| `frontend` | `templates/Dockerfile` | nginx serving the dashboard and forwarding API calls to `api` | Host `8080` to container `80` |

```mermaid
flowchart LR
    Browser[Browser] -->|8080| FE[frontend: nginx]
    FE -->|/predict /train /model| API[api: FastAPI]
    API -->|SQL| PG[(postgres)]
    API -->|tracking URI| ML[mlflow]
    ML -->|backend store| PG
```

Containers reach each other through Compose service names (`postgres`, `mlflow`, `api`). Inside a container, `localhost` refers to that container itself, never to another service.

### Startup order

Health checks control the order: `postgres` becomes healthy first, then `mlflow` (it needs the database), then `api` (it needs both), and finally `frontend` (it waits for the API).

## Persistent state

Compose declares these named volumes:

| Volume | Content |
|---|---|
| `pgdata` | PostgreSQL data directory (both databases) |
| `mlflow_artifacts` | MLflow artifact files (model files, charts) |
| `processed_data` | Generated train/test data |
| `artifacts` | Model, preprocessing and evaluation artifacts |
| `app_logs` | Application logs |

Named volumes survive normal container recreation. `docker compose down -v` deletes them and therefore the stored data.

## Important implementation boundaries

- The FastAPI `/train` endpoint runs the full pipeline synchronously inside the API process. A process-local lock returns HTTP 409 if another training request is already running.
- The prediction module loads the persisted pipeline and preprocessor from the configured artifact paths. The API reloads it after a successful training run.
- The model-health endpoint reads local evaluation files and encodes the images as base64 data URLs.
- The dashboard and the API share one origin because nginx forwards API paths to the API container, so no CORS setup is needed for the dashboard.
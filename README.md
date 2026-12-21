# Churn Signal: End-to-End MLflow Pipeline

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-EB5E28)
![MLflow](https://img.shields.io/badge/MLflow-0194E2?logo=mlflow&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-4169E1?logo=postgresql&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)
[![Docker images](https://github.com/<YOUR_GITHUB_USERNAME>/<YOUR_REPOSITORY>/actions/workflows/docker-images.yaml/badge.svg)](https://github.com/<YOUR_GITHUB_USERNAME>/<YOUR_REPOSITORY>/actions/workflows/docker-images.yaml)

An end-to-end machine learning project for **telecom customer churn prediction**. It combines a modular training pipeline, MLflow experiment tracking and model comparison, a FastAPI inference service, PostgreSQL prediction history, a browser dashboard, and a four-container Docker Compose setup. A GitHub Actions workflow builds the three images and pushes them to Docker Hub.

![Model health dashboard](docs/images/01-model-health.png)

## Table of contents

- [Project overview](#project-overview)
- [Key capabilities](#key-capabilities)
- [Screenshots](#screenshots)
- [Architecture](#architecture)
- [Machine learning workflow](#machine-learning-workflow)
- [Technology stack](#technology-stack)
- [Repository structure](#repository-structure)
- [Quick start with Docker](#quick-start-with-docker)
- [Run without Docker](#run-without-docker)
- [API endpoints](#api-endpoints)
- [MLflow tracking](#mlflow-tracking)
- [CI/CD with GitHub Actions](#cicd-with-github-actions)
- [Documentation](#documentation)
- [Known limitations](#known-limitations)
- [License](#license)

## Project overview

Churn Signal estimates whether a telecom customer is likely to leave a service. It uses the Telco Customer Churn dataset and a reusable ML pipeline that ingests data, checks data quality, transforms features, trains an XGBoost classifier with SMOTE, evaluates the model, and registers a candidate model only when it satisfies the project's comparison rule.

The FastAPI service exposes prediction and retraining endpoints. Each prediction is written to PostgreSQL, so prediction history can be reviewed and used as an additional source in a later ingestion run. A browser dashboard provides model-health, prediction and retraining views.

## Key capabilities

- **Modular pipeline:** ingestion, validation, transformation, training, evaluation and registration are separate stages.
- **Data-quality report:** records dataset dimensions, column details, null statistics, duplicate statistics, constant columns and memory usage.
- **Leakage-aware preprocessing:** imputation, scaling and one-hot encoding are fitted on the training split and applied to the test split.
- **Imbalanced-learning support:** SMOTE is part of the training pipeline.
- **Experiment tracking:** MLflow logs experiments, metrics and artifacts, with PostgreSQL as the tracking backend.
- **Candidate comparison:** a new model is registered only if both F1 and ROC-AUC are at least as good as the latest registered version.
- **Prediction API:** Pydantic validates input and the API returns a churn class and probability.
- **Prediction persistence:** PostgreSQL stores inputs, predicted churn, probability and creation time.
- **Dashboard:** model health (metrics, confusion matrix, feature importance, classification report), a prediction form and a retraining page.
- **Containerized runtime:** PostgreSQL, MLflow, API and an nginx frontend run as separate containers.
- **CI:** every push to `main` builds the three images and pushes them to Docker Hub.

## Screenshots

### Predict churn

Enter customer details and get a churn probability, shown as a retention signal.

![Predict churn](docs/images/02-predict-churn.png)

### Retrain from the dashboard

The retrain page runs the six pipeline stages and shows the outcome.

![Retrain model](docs/images/03-retrain.png)

### MLflow experiment tracking

<table>
  <tr>
    <td width="50%"><img src="docs/images/04-mlflow-experiments.png" alt="MLflow experiment runs"></td>
    <td width="50%"><img src="docs/images/05-model-registry.png" alt="MLflow model registry"></td>
  </tr>
  <tr>
    <td align="center">Experiment runs and metrics</td>
    <td align="center">Registered model versions</td>
  </tr>
</table>

### API documentation

![Swagger UI](docs/images/06-swagger-docs.png)

### Docker and CI/CD

<table>
  <tr>
    <td width="33%"><img src="docs/images/07-docker-containers.png" alt="Running containers"></td>
    <td width="33%"><img src="docs/images/08-github-actions.png" alt="GitHub Actions run"></td>
    <td width="33%"><img src="docs/images/09-docker-hub.png" alt="Docker Hub repositories"></td>
  </tr>
  <tr>
    <td align="center">Four containers running</td>
    <td align="center">GitHub Actions build</td>
    <td align="center">Images on Docker Hub</td>
  </tr>
</table>

## Architecture

### ML pipeline

```mermaid
flowchart TD
    A[Raw Telco Churn CSV] --> B[Data Ingestion]
    P[(PostgreSQL prediction history)] --> B
    B --> C[Ingested dataset]
    C --> D[Data Validation]
    D --> E[Validation JSON report]
    C --> F[Data Transformation]
    E --> F
    F --> G[Train / Test split]
    G --> H[Preprocessing]
    H --> J[XGBoost + SMOTE]
    J --> K[Model Evaluation]
    K --> L{Candidate meets registration rule?}
    L -->|Yes| M[MLflow Model Registry]
    L -->|No| N[Keep current registered model]
    M --> O[Prediction API]
    O --> P
    O --> Q[Web Dashboard]
    K --> Q
    R[MLflow Tracking Server] <--> K
    R <--> M
```

### Runtime services

```mermaid
flowchart LR
    Browser[Browser] -->|HTTP 8080| FE[frontend: nginx]
    FE -->|API calls| API[api: FastAPI]
    API -->|SQL| PG[(postgres: churn_db and mlflow_db)]
    API -->|tracking URI| ML[mlflow: tracking server]
    ML -->|backend store| PG
    ML --> MV[(MLflow artifacts volume)]
    API --> AV[(Application artifacts volume)]
```

Docker Compose defines four services: `postgres`, `mlflow`, `api` and `frontend`. nginx serves the dashboard and forwards `/predict`, `/train`, `/model/*` and the API docs to the API container, so the dashboard and API share one origin.

## Machine learning workflow

The pipeline is orchestrated by `src/train_pipeline.py` in this order:

1. **Data ingestion:** reads `data/raw/TelecomCustomerChurn.csv`, retrieves a limited set of prediction records from PostgreSQL, concatenates them and writes the combined dataset under `artifacts/ingestion/`.
2. **Data validation:** creates `artifacts/validation/validation_report.json` with shape, columns, nulls, duplicates, constant columns and memory usage.
3. **Data transformation:** converts the target to numeric, checks the configured null and duplicate thresholds, removes duplicate rows, splits the data and fits a preprocessing pipeline on the training split.
4. **Model training:** trains an XGBoost classifier with SMOTE and saves the pipeline.
5. **Model evaluation:** computes classification metrics, creates evaluation artifacts and logs to MLflow.
6. **Model registration:** compares the candidate with the latest registered model and registers it only if both F1 and ROC-AUC satisfy the rule.

See [Pipeline and Data](docs/pipeline-and-data.md) for details and thresholds.

## Technology stack

| Area | Technologies |
|---|---|
| Language | Python 3.12 |
| Data processing | pandas, NumPy |
| Machine learning | scikit-learn, XGBoost, imbalanced-learn (SMOTE) |
| Experiment tracking and registry | MLflow |
| API | FastAPI, Pydantic, Uvicorn |
| Database | PostgreSQL, psycopg2 |
| Frontend | HTML, CSS, JavaScript, nginx |
| Visualization | Matplotlib, Seaborn |
| Containers | Docker, Docker Compose |
| CI | GitHub Actions, Docker Hub |

## Repository structure

```text
.
├── .github/
│   └── workflows/
│       └── docker-images.yaml
├── api/
│   ├── Dockerfile
│   ├── main.py
│   └── schema.py
├── config/
│   └── config.yaml
├── data/
│   └── raw/
├── database/
│   └── db_connection.py
├── db/
│   ├── 01_create_mlflow_db.sql
│   └── init.sql
├── docs/
│   └── images/
├── artifacts/
├── LogHandler/
├── mlflow/
│   └── Dockerfile
├── prediction/
├── src/
│   ├── stages/
│   └── train_pipeline.py
├── templates/
│   ├── Dockerfile
│   ├── index.html
│   ├── script.js
│   └── style.css
├── .dockerignore
├── .env.example
├── docker-compose.yml
├── nginx.conf
├── requirements.txt
└── README.md
```

## Quick start with Docker

### Prerequisites

- Docker Desktop (or Docker Engine with the Compose plugin)

### 1. Clone the repository

```bash
git clone https://github.com/<YOUR_GITHUB_USERNAME>/<YOUR_REPOSITORY>.git
cd <YOUR_REPOSITORY>
```

### 2. Create the environment file

Copy `.env.example` to `.env` (do not commit it) and set the values:

```dotenv
DB_NAME=churn_db
DB_USER=postgres
DB_PASSWORD=change_me
DOCKERHUB_USERNAME=your_dockerhub_username
```

Use a simple password without special characters, because it is also used inside the MLflow database URL.

### 3. Build and start

```bash
docker compose up -d --build
```

The first build takes several minutes because the API image installs pandas, XGBoost and MLflow.

### 4. Open the services

| Service | URL |
|---|---|
| Dashboard | http://localhost:8080 |
| API docs (Swagger) | http://localhost:8000/docs |
| MLflow UI | http://localhost:5000 |

On the first start no model exists yet. Open the dashboard, go to **Retrain model** and run the pipeline once. After that, prediction and model health work.

### Useful commands

```bash
docker compose ps                # service status
docker compose logs -f api       # follow API logs
docker compose down              # stop, keep data
docker compose down -v           # stop and DELETE all volumes (database, models)
```

### Use the pre-built images from Docker Hub

After the GitHub Actions workflow has pushed the images, you can pull them instead of building:

```bash
docker compose pull
docker compose up -d
```

See [Docker](docs/docker.md) for the full container reference.

## Run without Docker

Requires Python 3.12, PostgreSQL and a running MLflow server.

```bash
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Create `.env`:

```dotenv
DB_HOST=localhost
DB_PORT=5432
DB_NAME=churn_db
DB_USER=postgres
DB_PASSWORD=change_me
TRACKING_URI=http://127.0.0.1:5000
```

Create the database and the `predictions` table, start MLflow, then run the API:

```bash
psql -U postgres -d churn_db -f db/init.sql
mlflow server --host 127.0.0.1 --port 5000
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

When the API runs outside Docker, serve the dashboard from `templates/` with any static server, or use the Docker setup above.

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/predict` | Predicts churn for one customer and stores the result |
| `POST` | `/train` | Runs the six-stage training pipeline |
| `GET` | `/model/health` | Returns evaluation report, classification report and evaluation images |

Interactive documentation is available at `/docs`.

### Example prediction request

```json
{
  "Gender": "Female",
  "SeniorCitizen": 0,
  "Partner": "Yes",
  "Dependents": "No",
  "Tenure": 12,
  "PhoneService": "Yes",
  "MultipleLines": "No",
  "InternetService": "Fiber optic",
  "OnlineSecurity": "No",
  "OnlineBackup": "Yes",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "Yes",
  "StreamingMovies": "Yes",
  "Contract": "Monthly",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Manual",
  "MonthlyCharges": 85.5,
  "TotalCharges": 1026.0
}
```

Example response:

```json
{
  "churn": "Yes",
  "prediction": 1,
  "probability": 0.82
}
```

The probability above is illustrative, not a guaranteed output for this sample.

## MLflow tracking

The evaluation and registration stages use an MLflow experiment named after the configured model, currently `XGBClassifier_pipeline`. Evaluation logs metrics and artifacts. The registry stage compares the candidate against the latest registered version.

The registration rule requires the candidate's F1 score **and** ROC-AUC to be greater than or equal to the stored model's values. If either is lower, the candidate is rejected and the current model stays.

In the Compose setup, MLflow stores its metadata in the `mlflow_db` database on the PostgreSQL container and its artifacts in a Docker volume. This suits a single-machine setup. See [MLflow and Model Registry](docs/mlflow-and-model-registry.md).

## CI/CD with GitHub Actions

`.github/workflows/docker-images.yaml` runs on every push to `main`. It builds three images and pushes them to Docker Hub:

| Image | Built from |
|---|---|
| `<dockerhub-username>/churn-signal-api` | `api/Dockerfile` |
| `<dockerhub-username>/churn-signal-mlflow` | `mlflow/Dockerfile` |
| `<dockerhub-username>/churn-signal-frontend` | `templates/Dockerfile` |

The workflow needs two repository secrets, `DOCKERHUB_USERNAME` and `DOCKERHUB_TOKEN`. See [CI/CD](docs/ci-cd.md).

## Documentation

| Document | Description |
|---|---|
| [Architecture](docs/architecture.md) | System components and how they communicate |
| [Pipeline and Data](docs/pipeline-and-data.md) | Stage-by-stage ML workflow and data handling |
| [MLflow and Model Registry](docs/mlflow-and-model-registry.md) | Experiments, metrics and the registration decision |
| [API and Dashboard](docs/api-and-dashboard.md) | API contract and dashboard behavior |
| [Configuration](docs/configuration.md) | YAML configuration and environment variables |
| [Docker](docs/docker.md) | Dockerfiles, Compose services, volumes and commands |
| [CI/CD](docs/ci-cd.md) | GitHub Actions workflow and Docker Hub images |
| [Security and Operations](docs/security-and-operations.md) | Secrets, persistence and known gaps |

## Known limitations

- Predictions stored in PostgreSQL are model outputs, not confirmed customer outcomes. Using them as training labels creates a self-training loop; treat it as a deliberate choice or replace them with verified labels.
- `/train` runs synchronously inside the API process, and the API runs one worker on purpose (the training lock and model reload are process-local).
- The API has no authentication and allows all CORS origins. Add authentication and restrict origins before exposing it publicly.
- The workflow publishes images only; it does not deploy them anywhere.

## License

See [LICENSE](LICENSE).
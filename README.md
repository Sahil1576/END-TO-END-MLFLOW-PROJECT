# Churn Signal — End-to-End MLflow Pipeline

An end-to-end machine learning project for **telecom customer churn prediction**, built around a modular training pipeline, MLflow experiment tracking, model comparison/registration, FastAPI inference, PostgreSQL prediction history, and a Docker-based runtime.

> **Deployment status:** The repository contains a GitHub Actions workflow intended for AWS ECR + EC2 deployment. The current workflow and Docker Compose configuration need the alignment described in [AWS Deployment](docs/aws-deployment.md) before they can be considered production-ready. This README does not claim that AWS deployment has already been completed.

## Table of contents

- [Project overview](#project-overview)
- [Key capabilities](#key-capabilities)
- [Architecture](#architecture)
- [Machine learning workflow](#machine-learning-workflow)
- [Technology stack](#technology-stack)
- [Repository structure](#repository-structure)
- [Getting started](#getting-started)
- [Run with Docker Compose](#run-with-docker-compose)
- [API endpoints](#api-endpoints)
- [MLflow tracking](#mlflow-tracking)
- [Configuration](#configuration)
- [AWS CI/CD deployment](#aws-cicd-deployment)
- [Documentation](#documentation)
- [Security and operational notes](#security-and-operational-notes)

## Project overview

Churn Signal estimates whether a telecom customer is likely to leave a service. It uses the Telco Customer Churn dataset and a reusable ML pipeline to ingest data, inspect data quality, transform features, train an XGBoost classifier with SMOTE, evaluate model performance, and register a candidate model only when it satisfies the project's comparison rule.

The FastAPI service exposes prediction and retraining endpoints. Each prediction is written to PostgreSQL so that prediction history can be reviewed and used as an additional source during a later ingestion run. A browser dashboard provides model-health, prediction, and retraining views.

## Key capabilities

- **Modular pipeline:** ingestion, validation, transformation, training, evaluation, and model registration are separate stages.
- **Data-quality report:** records dataset dimensions, column details, null statistics, duplicate statistics, constant columns, and memory usage.
- **Leakage-aware preprocessing:** numerical imputation/scaling and categorical imputation/one-hot encoding are fitted on the training split and applied to the test split.
- **Imbalanced-learning support:** SMOTE is included in the training pipeline.
- **Experiment tracking:** MLflow logs experiments, metrics, and model artifacts.
- **Candidate comparison:** registration logic compares a candidate's F1 and ROC-AUC metrics against the latest registered version; both metrics must be at least as good according to the current code.
- **Prediction API:** validates input with Pydantic and returns a churn class and probability.
- **Prediction persistence:** PostgreSQL stores prediction inputs, predicted churn, probability, and creation time.
- **Model-health view:** serves evaluation JSON, classification metrics, confusion-matrix image, and feature-importance image.
- **Containerized services:** Docker Compose coordinates the API, MLflow server, and PostgreSQL.

## Architecture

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
    H --> I[Training data]
    I --> J[XGBoost + SMOTE]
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
    Browser[Browser] -->|HTTP :8000| API[FastAPI container]
    API -->|SQL| DB[(PostgreSQL container)]
    API -->|tracking URI| MLflow[MLflow container]
    MLflow --> MLflowVolume[(MLflow volume)]
    DB --> DBVolume[(PostgreSQL volume)]
    API --> Artifacts[(Application artifacts volume)]
```

The Compose file defines three services: `api`, `mlflow`, and `postgres`. The API and MLflow services are configured to use the same application image, but start with different commands.

## Machine learning workflow

The pipeline is orchestrated by `src/train_pipeline.py` in this order:

1. **Data ingestion** — reads `data/raw/TelecomCustomerChurn.csv`, retrieves a limited set of prediction records from PostgreSQL, concatenates the records, and writes the combined dataset under `artifacts/ingestion/`.
2. **Data validation** — creates `artifacts/validation/validation_report.json` with dataset shape, columns, nulls, duplicates, constant columns, and memory usage.
3. **Data transformation** — reads the ingested CSV and validation report, converts the target to numeric, checks configured null and duplicate thresholds, removes duplicate rows, splits the dataset, and fits a preprocessing pipeline on training data.
4. **Model training** — trains an XGBoost classifier with SMOTE and saves the training pipeline.
5. **Model evaluation** — evaluates the candidate using classification metrics and generates evaluation artifacts; the evaluation stage also logs to MLflow.
6. **Model registration** — compares candidate metrics with the latest registered model and registers the candidate only if both F1 and ROC-AUC satisfy the comparison rule.

See [Pipeline and Data](docs/pipeline-and-data.md) for details and thresholds.

## Technology stack

| Area | Technologies |
|---|---|
| Language | Python 3.12 |
| Data processing | pandas, NumPy |
| Machine learning | scikit-learn, XGBoost, imbalanced-learn / SMOTE |
| Experiment tracking and registry | MLflow |
| API | FastAPI, Pydantic, Uvicorn |
| Database | PostgreSQL, psycopg2, SQLAlchemy dependency |
| Visualization | Matplotlib, Seaborn |
| Containerization | Docker, Docker Compose |
| CI/CD target | GitHub Actions, AWS ECR, AWS EC2, IAM OIDC |

## Repository structure

```text
.
├── .github/
│   └── workflows/
│       └── deploy.yaml
├── api/
│   ├── main.py
│   └── schema.py
├── config/
│   └── config.yaml
├── database/
│   ├── db_connection.py
│   └── init.sql
├── data/
│   ├── raw/
│   ├── interim/
│   └── processed/
├── artifacts/
│   ├── ingestion/
│   ├── validation/
│   ├── transformation/
│   ├── training/
│   └── evaluation/
├── experiments/
├── LogHandler/
├── prediction/
├── src/
│   ├── stages/
│   │   ├── data_ingestion.py
│   │   ├── data_validation.py
│   │   ├── data_transformation.py
│   │   ├── model_training.py
│   │   ├── model_evaluation.py
│   │   └── model_register.py
│   └── train_pipeline.py
├── templates/
├── Dockerfile
├── Docker compose
├── requirements.txt
└── README.md
```

The archive supplied for documentation also contained local environment, Git metadata, MLflow run artifacts, and generated model/data artifacts. Those are runtime or local-state files rather than documentation prerequisites; see [Security and Operations](docs/security-and-operations.md) before publishing the repository.

## Getting started

### Prerequisites

- Python 3.12
- Git
- PostgreSQL (if running without Compose)
- Docker Engine and Docker Compose plugin (for containerized execution)

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd <YOUR_REPOSITORY_DIRECTORY>
```

### 2. Create a virtual environment

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a local `.env` file in the repository root. Do not commit it.

```dotenv
DB_HOST=localhost
DB_PORT=5432
DB_NAME=churn_db
DB_USER=postgres
DB_PASSWORD=change_me

# MLflow tracking URI used by evaluation and registration code.
# For a local MLflow server, use the URI appropriate to your setup.
TRACKING_URI=http://127.0.0.1:5000
```

The Compose configuration overrides the API container's database hostname to `postgres` and sets `MLFLOW_TRACKING_URI`. However, the model evaluation and registration modules read `TRACKING_URI`; ensure the container environment includes the variable expected by those modules (see [Configuration](docs/configuration.md)).

### 5. Prepare PostgreSQL

Create the database and apply the schema:

```bash
psql -U postgres -d churn_db -f database/init.sql
```

Ensure the `predictions` table exists before using prediction persistence or running ingestion.

### 6. Start MLflow tracking server

The supplied Compose configuration starts MLflow automatically when its path and environment issues are corrected. For a separate local run, use a tracking server configured with a persistent backend and artifact storage, then set `TRACKING_URI` to its reachable URL.

### 7. Run the API

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

Open:

- Dashboard: `http://localhost:8000/` (redirects to `/app/` when the frontend directory is configured)
- Swagger UI: `http://localhost:8000/docs`
- OpenAPI schema: `http://localhost:8000/openapi.json`

**Important:** the supplied API code looks for a directory named `frontend/`, while the uploaded project archive contains the browser assets under `templates/`. The dashboard will not be served from that archive layout until the directory is aligned. See [API and Dashboard](docs/api-and-dashboard.md).

## Run with Docker Compose

The supplied Compose file is named `Docker compose` (with a space and no `.yaml` extension). Docker Compose supports explicit file selection:

```bash
docker compose -f "Docker compose" up -d --build
```

Check services and logs:

```bash
docker compose -f "Docker compose" ps
docker compose -f "Docker compose" logs -f
```

Stop containers:

```bash
docker compose -f "Docker compose" down
```

Do **not** add `-v` unless you intentionally want to delete named volumes and the data stored in them.

The uploaded Compose file currently references `./db/init.sql`, while the project schema file is `database/init.sql`. It also bind-mounts `./data/raw`, which must exist on the host. Resolve the initialization-file path before relying on first-time database initialization. See [Docker](docs/docker.md).

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/` | Redirects to the dashboard path `/app/` |
| `GET` | `/model/health` | Returns evaluation report, classification report, and available evaluation images |
| `POST` | `/predict` | Predicts churn for one customer and persists the result |
| `POST` | `/train` | Runs the six-stage training pipeline |

Interactive API documentation is available at `/docs`.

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

The evaluation and registration stages set an MLflow experiment based on the configured model name, currently `XGBClassifier_pipeline`. The evaluation stage logs model metrics and artifacts. The registry stage searches registered model versions and compares the candidate against the latest version.

The current registration rule requires the candidate's F1 score **and** ROC-AUC to be greater than or equal to the stored model's respective metrics. If either metric is lower, the candidate is rejected and the current model is retained.

The Compose MLflow service uses SQLite backend storage and a persistent Docker volume for its MLflow directory. This is suitable for a single-instance demonstration setup, not a substitute for a production-managed tracking database and durable artifact store. See [MLflow and Model Registry](docs/mlflow-and-model-registry.md).

## Configuration

Most pipeline file paths and model parameters are in `config/config.yaml`. Database credentials and service connection details are supplied through environment variables.

See [Configuration](docs/configuration.md).

## AWS CI/CD deployment

The repository includes `.github/workflows/deploy.yaml`, intended to:

1. Trigger on pushes to `main` or manual workflow dispatch.
2. Authenticate GitHub Actions to AWS using OIDC.
3. Build a Docker image.
4. Push a commit-SHA tag and `latest` tag to Amazon ECR.
5. SSH into EC2 and update the Compose application.

Before enabling it, align the Compose filename and production image configuration, correct the SQL initialization path, ensure all required files and environment variables exist on EC2, configure IAM roles and instance permissions, and test health/rollback behavior.

Follow the deployment checklist in [AWS Deployment](docs/aws-deployment.md). Never commit AWS keys, EC2 private keys, `.env` files, or database passwords.

## Documentation

| Document | Description |
|---|---|
| [Architecture](docs/architecture.md) | System components and how they communicate |
| [Pipeline and Data](docs/pipeline-and-data.md) | Stage-by-stage ML workflow and data handling |
| [MLflow and Model Registry](docs/mlflow-and-model-registry.md) | Experiments, metrics, registration decision |
| [API and Dashboard](docs/api-and-dashboard.md) | API contracts and frontend behavior |
| [Configuration](docs/configuration.md) | YAML configuration and environment variables |
| [Docker](docs/docker.md) | Dockerfile, Compose services, volumes, commands |
| [AWS Deployment](docs/aws-deployment.md) | ECR, EC2, GitHub Actions, OIDC and deployment checks |
| [Security and Operations](docs/security-and-operations.md) | Secrets, persistence, production checklist and known gaps |

## Security and operational notes

- The supplied archive included a `.env` file. Treat its values as secrets: do not publish it. If it contained real credentials and was shared or committed, rotate them.
- Exclude `.venv/`, `.git/` (unless intentionally preserving repository history), `__pycache__/`, local secrets, and unnecessary generated state from source archives and Docker build context.
- Keep PostgreSQL and MLflow data in persistent storage. Do not rely on a container writable layer for durable state.
- Restrict CORS origins before exposing the API publicly; the current code uses `allow_origins=["*"]`.
- Add authentication and authorization before exposing prediction, retraining, or MLflow endpoints to the public internet.
- Use HTTPS through a reverse proxy or load balancer for public deployment.
- Validate and test the production Compose file and CI/CD workflow before enabling automatic deployment.

## License

See [LICENSE](LICENSE).

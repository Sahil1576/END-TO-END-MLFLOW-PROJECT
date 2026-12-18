# API and Dashboard

## Base URL

Local default:

`http://localhost:8000`

FastAPI interactive documentation:

`http://localhost:8000/docs`

OpenAPI schema:

`http://localhost:8000/openapi.json`

## Endpoints

### `GET /`

Redirects the browser to `/app/`.

The API mounts a static directory named `frontend/` at `/app` only if that directory exists.

### `POST /predict`

Accepts one customer record validated by `PredictionRequest` in `api/schema.py`.

Required fields:

| Field | Expected type / values |
|---|---|
| `Gender` | String |
| `SeniorCitizen` | Integer |
| `Partner` | Yes/No |
| `Dependents` | Yes/No |
| `Tenure` | Non-negative integer |
| `PhoneService` | Yes/No |
| `MultipleLines` | Yes/No |
| `InternetService` | Fiber optic / DSL / No |
| `OnlineSecurity` | Yes/No |
| `OnlineBackup` | Yes/No |
| `DeviceProtection` | Yes/No |
| `TechSupport` | Yes/No |
| `StreamingTV` | Yes/No |
| `StreamingMovies` | Yes/No |
| `Contract` | Monthly / One year / Two year |
| `PaperlessBilling` | Yes/No |
| `PaymentMethod` | Manual / Bank transfer (automatic) / Credit card (automatic) |
| `MonthlyCharges` | Non-negative number |
| `TotalCharges` | Non-negative number |

Response shape:

```json
{
  "churn": "Yes",
  "prediction": 1,
  "probability": 0.82
}
```

The values shown are illustrative. `prediction` is `1` for churn and `0` for no churn. The `probability` is the model's predicted probability for the positive class.

The prediction module applies the saved preprocessor and model pipeline, then attempts to write the prediction and input values to PostgreSQL.

### `POST /train`

Runs the full pipeline:

1. Ingestion
2. Validation
3. Transformation
4. Training
5. Evaluation
6. Model registration

A process-local lock returns HTTP 409 if another training request is already running in the same API process. A failed or rejected candidate is handled by the API's artifact backup/restore logic.

This endpoint can consume significant CPU and memory and should not be exposed publicly without authentication and authorization.

### `GET /model/health`

Returns a combined model-health payload containing:

- Evaluation JSON, when present.
- Classification report converted into JSON rows, when present.
- Confusion matrix image encoded as a base64 data URL, when present.
- Feature-importance image encoded as a base64 data URL, when present.
- A status of `not_trained`, `partial`, or `ready` based on which sections are available.
- Last evaluation file modification time, when the report exists.

## Dashboard

The supplied HTML contains three dashboard views:

- **Model health:** displays held-out evaluation results and visual artifacts.
- **Predict churn:** collects customer attributes and displays the prediction.
- **Retrain model:** starts the training endpoint and displays progress/status.

### Important directory mismatch

The archive contains dashboard assets under `templates/` (`index.html`, `style.css`, `script.js`). However, `api/main.py` defines:

`FRONTEND_DIR = BASE_DIR / "frontend"`

and mounts that directory at `/app`.

Therefore the dashboard files will not be served from the supplied archive layout unless the assets are moved/copied into a `frontend/` directory or the API mount is changed to point to the actual directory. Also verify that the JavaScript calls the correct API paths and that the MLflow link is not hard-coded to `127.0.0.1` for a remote deployment.

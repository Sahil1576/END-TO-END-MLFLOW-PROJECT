# API and Dashboard

## Base URLs

With the Docker Compose setup:

| What | URL |
|---|---|
| Dashboard (nginx) | `http://localhost:8080` |
| API | `http://localhost:8000` |
| Swagger UI | `http://localhost:8000/docs` |
| OpenAPI schema | `http://localhost:8000/openapi.json` |
| MLflow UI | `http://localhost:5000` |

The dashboard container also forwards `/predict`, `/train`, `/model/*`, `/docs` and `/openapi.json` to the API, so the dashboard can call the API on its own origin.

## Endpoints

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

The values are illustrative. `prediction` is `1` for churn and `0` for no churn. `probability` is the model's predicted probability for the positive class.

The prediction module applies the saved preprocessor and model pipeline, then writes the prediction and input values to PostgreSQL.

### `POST /train`

Runs the full pipeline:

1. Ingestion
2. Validation
3. Transformation
4. Training
5. Evaluation
6. Model registration

A process-local lock returns HTTP 409 if another training request is already running in the same API process. If a candidate fails or is rejected, the API restores the backed-up artifacts, so the previously working model keeps serving predictions.

This endpoint can use a lot of CPU and memory and should not be exposed publicly without authentication and authorization.

### `GET /model/health`

Returns one combined payload with:

- The evaluation JSON, when present.
- The classification report converted into JSON rows, when present.
- The confusion matrix image as a base64 data URL, when present.
- The feature-importance image as a base64 data URL, when present.
- A status of `not_trained`, `partial` or `ready`, based on which sections exist.
- The last evaluation file modification time, when the report exists.

### `GET /`

Redirects to `/app/`. The API mounts a static directory named `frontend/` at `/app` only if that directory exists. In the Compose setup the dashboard is served by the nginx container on port `8080` instead, so this route is not needed.

## Dashboard

The dashboard (`templates/index.html`, `style.css`, `script.js`) has three views:

- **Model health:** metrics (accuracy, precision, recall, F1, ROC-AUC, cross-validated F1), confusion matrix, feature importance, classification report table and training setup. Sections whose files are missing show a placeholder instead of failing.
- **Predict churn:** a form with the allowed values for every field. Dependent fields are locked automatically (for example, when internet service is "No", the add-on services are set to "No internet service"). The result shows the churn probability as a retention signal.
- **Retrain model:** starts `POST /train`, shows the six stages and reports success, a rejected candidate, or an error.

The sidebar shows whether the API is reachable and links to the API docs and the MLflow UI. The MLflow link uses the same host as the page with port `5000`.
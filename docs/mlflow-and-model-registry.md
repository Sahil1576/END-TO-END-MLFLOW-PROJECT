# MLflow Tracking and Model Registry

## Role of MLflow

MLflow is used by the evaluation and registration stages to track candidate model experiments and model versions.

The current code sets the tracking URI from the `TRACKING_URI` environment variable and sets an experiment name derived from the configured model name:

`XGBClassifier_pipeline`

## What is tracked

The evaluation code logs model evaluation metrics and artifacts. The implementation includes classification metrics and visual/report artifacts such as the confusion matrix, feature importance and ROC curve. The registry stage logs/registers a candidate model with its signature and model metadata where configured in the source.

## Candidate registration rule

The registration stage searches registered model versions and reads metrics from the latest version. It then compares the candidate's:

- `f1_score`
- `roc_auc_score`

The candidate is accepted only when both candidate metrics are greater than or equal to the previous registered version's corresponding metrics.

If the candidate fails either comparison, the code raises a rejection condition and does not register it as the new version. The API has handling for the "did not improve" case and restores the backed-up local model artifacts.

## Tracking URI configuration

The evaluation and registration modules read `TRACKING_URI`. The Compose file currently sets `MLFLOW_TRACKING_URI` for the API service, which is a different environment variable. Ensure `TRACKING_URI` is also set to the internal MLflow service URL (for example `http://mlflow:5000`) or update the Python code consistently to use one variable name.

From inside the API container, `localhost:5000` refers to the API container itself. Use the Compose service hostname `mlflow` to reach the MLflow container.

## Current Compose storage

The supplied Compose file starts MLflow with:

- SQLite backend store: `/mlflow/mlflow.db`
- Artifact serving enabled.
- Artifact destination: `/mlflow/artifacts`
- Named volume: `mlflow_data`

This preserves the MLflow directory across ordinary container recreation. For a more robust production deployment, use a managed relational backend such as Amazon RDS for metadata and Amazon S3 for artifacts, with backups, access control and lifecycle policies.

## Operational recommendations

- Back up the tracking database and artifact store.
- Keep MLflow private or protect it with authentication and network restrictions.
- Do not treat a registered model as automatically safe for production; add a release approval or deployment gate.
- Keep model version, source-code revision, training-data version and evaluation metrics traceable.
- Test that the model artifact can be loaded by the inference service after deployment.

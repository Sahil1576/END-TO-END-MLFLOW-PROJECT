# Security and Operations

## Secrets and uploaded archive hygiene

The supplied project archive contained a `.env` file, `.git/` metadata and a `.venv/` environment directory.

Before publishing or sharing the repository:

- Remove `.env` from the Git index and ensure it is ignored.
- If real credentials were included in the archive or committed to Git, rotate them. Removing a file in a later commit does not erase it from Git history.
- Do not commit EC2 private keys, AWS access keys, database passwords or tokens.
- Keep local virtual environments out of source control.
- Avoid uploading local MLflow state, large generated model artifacts, caches and temporary files unless they are intentionally versioned.

Suggested `.gitignore` additions:

```gitignore
.env
.env.*
!.env.example
.venv/
venv/
__pycache__/
*.py[cod]
.pytest_cache/
.mlflow/
mlruns/
```

Review which datasets and model artifacts should be versioned. Do not blindly ignore artifacts that are required for a reproducible release; store durable production artifacts in a managed artifact store.

## API security

The current FastAPI application configures CORS with `allow_origins=["*"]`. Restrict allowed origins to the real dashboard domain before public deployment.

Add authentication and authorization for:

- `POST /train`
- `POST /predict` if customer data is sensitive or access is restricted
- MLflow tracking and model registry
- Any administrative dashboard functionality

Do not expose PostgreSQL directly to the public internet. Keep database and internal MLflow traffic on private networking.

## Network and transport security

- Use HTTPS through an Application Load Balancer, reverse proxy or another TLS termination layer.
- Limit EC2 security-group inbound rules to the required sources and ports.
- Keep SSH restricted to a trusted administrative IP range or use a managed access option such as AWS Systems Manager.
- Do not expose MLflow port `5000` publicly without authentication and access controls.

## Persistence and backups

The Compose file uses named volumes for PostgreSQL, MLflow data, generated artifacts, processed data and logs. Container replacement does not normally remove named volumes.

For AWS, plan persistent storage and backups explicitly. A single EC2 host with local Docker volumes is a useful learning deployment, but it is not highly available and can lose data if the instance or its storage is lost.

## Training endpoint operations

The `/train` endpoint runs a full model pipeline. It can take time and use CPU/RAM. The current lock is process-local and the Dockerfile intentionally starts one Uvicorn worker. For production, consider moving training to a background job/worker or managed orchestration service, with durable job status and access control.

## Prediction data and retraining

Prediction records are not confirmed ground-truth labels. Do not treat model predictions as true churn outcomes without a clear pseudo-labeling strategy or later verification. This can reinforce the current model's errors.

## Deployment safety

The current workflow does not include a post-deploy health check, automated rollback, or zero-downtime strategy. Add these before relying on unattended production deployments. Keep image tags immutable (commit SHA) and retain a known-good prior tag for rollback.

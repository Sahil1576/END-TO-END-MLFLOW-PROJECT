# Docker and Docker Compose

## Dockerfile

The Dockerfile builds the application image.

The current file:

- Uses `python:3.12-slim`.
- Sets Python and Matplotlib environment variables for container execution.
- Installs `libgomp1`, required by XGBoost's OpenMP runtime.
- Sets `/app` as the working directory.
- Installs Python dependencies from `requirements.txt`.
- Creates a non-root `appuser`.
- Copies the project source into the image.
- Creates runtime directories for data, artifacts, logs and MLflow.
- Runs the application as the non-root user.
- Exposes port `8000`.
- Defines a health check against the FastAPI OpenAPI endpoint.
- Starts Uvicorn with one worker.

One worker is intentional in the current implementation because training lock and predictor reload state are process-local.

## Docker Compose services

The supplied Compose file defines:

### `postgres`

- Uses `postgres:16-alpine`.
- Reads database name, username and password from environment variables.
- Persists database files in `pgdata`.
- Publishes host port `5433` to container port `5432`.
- Uses `pg_isready` as a health check.

### `mlflow`

- Reuses the application image but overrides the default command to start `mlflow server`.
- Publishes port `5000`.
- Stores its SQLite backend and artifacts under `/mlflow`.
- Persists that directory in `mlflow_data`.
- Defines an HTTP health check.

### `api`

- Reuses the application image and its default Uvicorn command.
- Loads `.env`.
- Sets the database host to the Compose service name `postgres`.
- Sets an MLflow URL using the service name `mlflow`.
- Waits for PostgreSQL and MLflow health checks.
- Mounts raw data read-only and mounts named volumes for processed data, artifacts and logs.

## YAML anchor

The Compose extension `x-app: &app` defines shared image/build settings. The merge key `<<: *app` reuses those settings for both `mlflow` and `api`. The `mlflow` service overrides the image's default command; the `api` service uses the Dockerfile command.

## Current Compose file alignment items

Before using the supplied file, address these repository-specific mismatches:

1. **Compose filename:** it is named `Docker compose`, not the conventional `docker-compose.yml`. Either rename it or always pass `-f "Docker compose"`.
2. **SQL init path:** Compose mounts `./db/init.sql`, but the uploaded repository stores the schema at `database/init.sql`. Correct the mount path.
3. **Tracking environment variable:** Compose sets `MLFLOW_TRACKING_URI`, while Python evaluation and registry code read `TRACKING_URI`. Set the variable expected by the code or standardize the code and Compose.
4. **Raw data bind mount:** `./data/raw` must exist on the EC2 host if it remains a bind mount. Alternatively include the raw data in the image or download it from durable object storage at runtime.
5. **ECR production image:** the current Compose anchor uses `build: .` and `image: churn-signal:latest`. The GitHub workflow exports `IMAGE_URI`, but this Compose file does not consume it. For EC2 deployment, configure the app services to use the ECR image reference, such as `image: ${IMAGE_URI}`, and remove `build: .` from the EC2 production Compose configuration.
6. **Frontend directory:** the API expects `frontend/`, while the archive contains `templates/`.
7. **Database persistence:** do not remove the `pgdata` volume during an application update.

## Common commands

```bash
# Build and start
docker compose -f "Docker compose" up -d --build

# List services
docker compose -f "Docker compose" ps

# Follow all logs
docker compose -f "Docker compose" logs -f

# Follow one service
docker compose -f "Docker compose" logs -f api

# Pull configured images
docker compose -f "Docker compose" pull

# Restart
docker compose -f "Docker compose" restart

# Stop and remove containers/networks, retain named volumes
docker compose -f "Docker compose" down
```

`docker compose down -v` removes named volumes. Use it only when data deletion is intended.

# Docker and Docker Compose

## Images

The project builds three images from three Dockerfiles. All builds use the repository root as the build context.

### `api/Dockerfile`: API

- Starts from `python:3.12-slim`.
- Installs `libgomp1`, which XGBoost needs.
- Installs the Python packages from `requirements.txt` before copying the code, so code changes do not reinstall the libraries.
- Copies the project and creates the folders the pipeline writes to (`artifacts/...`, `data/processed`, `logs`).
- Sets `MPLBACKEND=Agg` so Matplotlib can save charts without a display.
- Exposes port `8000` and starts `uvicorn api.main:app` with one worker.

One worker is intentional: the training lock and the model reload state are process-local.

### `mlflow/Dockerfile`: MLflow server

- Starts from `python:3.12-slim`.
- Installs `mlflow` (a pinned version) and `psycopg2-binary`, which MLflow needs for the PostgreSQL backend.
- The start command is set in `docker-compose.yml`.

The MLflow version in this Dockerfile must match the `mlflow` version in `requirements.txt`, because the API is the MLflow client and this container is the server.

### `templates/Dockerfile`: frontend

- Starts from `nginx:alpine`.
- Copies `nginx.conf` and the dashboard files in `templates/`.
- nginx serves the static files and forwards `/predict`, `/train`, `/model/*`, `/docs` and `/openapi.json` to the API container. The `/train` route has a long read timeout because training can take minutes.

### `.dockerignore`

Keeps the virtual environment, caches, Git data, `.env`, local MLflow state, notebooks, generated artifacts and logs out of the build context.

## Docker Compose services

### `postgres`

- Uses `postgres:16-alpine`.
- Reads database name, user and password from `.env`.
- Persists data in `pgdata`.
- Runs every SQL file in `./db` on first start: `01_create_mlflow_db.sql` creates the `mlflow_db` database, then `init.sql` creates the `predictions` table in `churn_db`.
- Publishes host port `5433` to container port `5432`, so a database tool can connect without clashing with a local PostgreSQL on `5432`.
- Has a `pg_isready` health check.

The SQL files run only when the data directory is empty. If the `pgdata` volume already exists, run `docker compose down -v` once to recreate it.

### `mlflow`

- Builds from `mlflow/Dockerfile`.
- Starts `mlflow server` with the PostgreSQL `mlflow_db` database as backend store and artifact serving enabled, so the API uploads artifacts through the server.
- Stores artifacts in the `mlflow_artifacts` volume.
- Allows the host names `mlflow`, `localhost` and `127.0.0.1` (MLflow 3 rejects unknown host names by default).
- Publishes port `5000` and has an HTTP health check.

### `api`

- Builds from `api/Dockerfile`.
- Loads `.env` and overrides the connection settings for the container network: `DB_HOST=postgres`, `DB_PORT=5432` and the MLflow URL `http://mlflow:5000`.
- Waits for healthy `postgres` and `mlflow` containers.
- Mounts named volumes for processed data, artifacts and logs.
- Publishes port `8000` and has an HTTP health check on `/openapi.json`.

### `frontend`

- Builds from `templates/Dockerfile`.
- Waits for a healthy `api`.
- Publishes host port `8080` to container port `80`.

## Image names

Each service builds locally and is also tagged with its Docker Hub name:

| Service | Image name |
|---|---|
| `mlflow` | `<DOCKERHUB_USERNAME>/churn-signal-mlflow:latest` |
| `api` | `<DOCKERHUB_USERNAME>/churn-signal-api:latest` |
| `frontend` | `<DOCKERHUB_USERNAME>/churn-signal-frontend:latest` |

These are the same names the GitHub Actions workflow pushes (see [CI/CD](ci-cd.md)), so `docker compose pull` downloads the images built by the workflow.

## Common commands

```bash
# Build and start in the background
docker compose up -d --build

# Start with images already built or pulled
docker compose up -d

# Download the latest images from Docker Hub
docker compose pull

# List services and their health
docker compose ps

# Follow logs
docker compose logs -f
docker compose logs -f api

# Rebuild one service
docker compose up -d --build api

# Open a shell inside a container
docker compose exec api bash

# Stop and remove containers and networks, keep volumes
docker compose down
```

`docker compose down -v` also removes the named volumes (database, models, MLflow data). Use it only when you want to delete that data.

After changing `nginx.conf`, rebuild the frontend (`docker compose up -d --build frontend`). To check the config, run `docker compose exec frontend nginx -t`.

## Troubleshooting

| Problem | Likely cause and fix |
|---|---|
| `error during connect` or `cannot find the file specified` | Docker Desktop is not running. Start it. |
| `DOCKERHUB_USERNAME .env ma set karo` | Add `DOCKERHUB_USERNAME` to `.env`. |
| `port is already allocated` | Another program uses that port (for example a local MLflow on `5000`). Stop it. |
| `mlflow_db does not exist` | The `pgdata` volume was created before the SQL files existed. Run `docker compose down -v`, then start again. |
| API stays `unhealthy` | Read `docker compose logs api`. |
| Dashboard shows "host not found: api" | Run `docker compose restart frontend`. |
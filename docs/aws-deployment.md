# AWS Deployment and CI/CD

## Target deployment flow

The intended workflow is:

```mermaid
flowchart TD
    A[Push to main] --> B[GitHub Actions]
    B --> C[Checkout and validation]
    C --> D[Authenticate to AWS with GitHub OIDC]
    D --> E[Build Docker image]
    E --> F[Push SHA tag and latest tag to ECR]
    F --> G[SSH to EC2]
    G --> H[Authenticate EC2 to ECR using instance role]
    H --> I[Pull new image]
    I --> J[Recreate API and MLflow containers]
    J --> K[Health check]
```

The repository contains `.github/workflows/deploy.yaml`, which implements much of this intended flow. It should be treated as a starting point, not a verified production deployment.

## AWS resources

Create and configure:

1. **Amazon ECR repository** for the application image.
2. **EC2 instance** with Docker Engine, Docker Compose plugin and AWS CLI installed.
3. **EC2 instance IAM role** with permission to pull from the specific ECR repository.
4. **GitHub OIDC identity provider** in IAM.
5. **GitHub Actions IAM role** with narrowly scoped permission to authenticate and push to the ECR repository.
6. **Security group** allowing only required inbound traffic. Do not expose PostgreSQL port `5432` or MLflow port `5000` publicly by default.
7. **Persistent storage and backups** for PostgreSQL and MLflow metadata/artifacts. For a more production-oriented setup, consider RDS PostgreSQL and S3 for MLflow artifacts.

## GitHub Actions configuration

The current workflow expects these repository variables:

| Variable | Meaning |
|---|---|
| `AWS_REGION` | AWS region, for example `ap-south-1` |
| `ECR_REPOSITORY` | ECR repository name |
| `AWS_ROLE_ARN` | IAM role assumed by GitHub Actions using OIDC |
| `EC2_HOST` | EC2 public IP or DNS name |
| `EC2_USER` | SSH user for the EC2 AMI |

It expects this secret:

| Secret | Meaning |
|---|---|
| `EC2_SSH_KEY` | Private SSH key used by the workflow to connect to EC2 |

Prefer OIDC for GitHub-to-AWS authentication rather than storing long-lived AWS access keys. Restrict the IAM trust policy to the intended GitHub organization/user, repository, and branch or GitHub environment.

The EC2 instance should use an instance profile with ECR pull permissions. Do not put AWS access keys in the application `.env`.

## Required EC2 files

The workflow connects to EC2 and runs:

`cd /opt/mlflow-app`

Therefore the directory must exist and contain the production Compose file and runtime configuration, including:

- A production Compose file that references the ECR image.
- A protected `.env` file containing application/database configuration.
- Any required raw dataset or a reliable mechanism to retrieve it.
- The correct database initialization strategy.

Do not expect the GitHub workflow to create these files automatically; the current workflow does not copy the Compose file or `.env` to EC2.

## Required production Compose behavior

The production Compose configuration should use the image pushed by GitHub Actions. For example, the API and MLflow services can share an image variable:

```yaml
x-app: &app
  image: ${IMAGE_URI}
  pull_policy: always

services:
  api:
    <<: *app
    # API uses the Dockerfile default command.

  mlflow:
    <<: *app
    command:
      - mlflow
      - server
      - --host=0.0.0.0
      - --port=5000
      - --backend-store-uri=sqlite:////mlflow/mlflow.db
      - --serve-artifacts
      - --artifacts-destination=/mlflow/artifacts
```

This is an illustrative production adjustment, not a complete replacement for the repository's Compose file. Preserve the existing PostgreSQL, health checks, volumes, ports and environment settings, and correct the project-specific paths. The API container must receive `TRACKING_URI=http://mlflow:5000` unless the Python code is changed to read `MLFLOW_TRACKING_URI`.

Do not publish MLflow or PostgreSQL ports to the public internet unless there is a deliberate, secured access design.

## Important mismatches in the current workflow

The current workflow:

- Is triggered on pushes to `main` and manual dispatch.
- Uses GitHub OIDC to assume an AWS role.
- Builds and pushes commit-SHA and `latest` tags to ECR.
- SSHes to EC2, exports `IMAGE_URI`, runs `docker compose pull`, and then `docker compose up -d`.

However, the supplied Compose file is named `Docker compose`, while the workflow invokes `docker compose` without `-f`. The workflow expects Compose configuration in the EC2 working directory, normally a file named `compose.yaml`, `compose.yml`, `docker-compose.yaml`, or `docker-compose.yml`.

More importantly, the supplied Compose file defines `build: .` and a fixed local image name. It does not use `${IMAGE_URI}`. Therefore exporting `IMAGE_URI` in the workflow does not by itself make Compose deploy the ECR image. Update the production Compose file to use the ECR image URI.

The workflow currently prints a success message after `docker compose up -d`, but it does not perform an application-level health check or rollback to the previous image if the new deployment fails. Add those steps before treating the workflow as production-ready.

## Recommended deployment sequence

1. Fix the Compose filename and production image references.
2. Fix `./db/init.sql` to point to the actual schema file or use an explicit migration/init process.
3. Align `TRACKING_URI` and `MLFLOW_TRACKING_URI`.
4. Resolve the `frontend/` versus `templates/` directory mismatch.
5. Decide how the raw CSV reaches EC2 and persists across deployments.
6. Create ECR, IAM OIDC role, EC2 instance role and security group.
7. Install Docker, Compose and AWS CLI on EC2.
8. Create `/opt/mlflow-app` and place the production Compose file and protected environment file there.
9. Test ECR login and image pull manually on EC2.
10. Run Compose manually and verify API, MLflow and PostgreSQL health.
11. Configure GitHub variables and secret.
12. Push to `main` and inspect the GitHub Actions logs.
13. Verify the running image tag on EC2 and test `/docs`, `/model/health`, prediction and database persistence.

## Post-deployment checks

On EC2:

```bash
cd /opt/mlflow-app
docker compose ps
docker compose logs --tail=200 api
docker compose logs --tail=200 mlflow
docker compose logs --tail=200 postgres
```

Check the API from the instance:

```bash
curl -f http://localhost:8000/openapi.json
curl -f http://localhost:8000/model/health
```

Also verify that:

- A test prediction returns the expected response structure.
- The prediction is written to PostgreSQL.
- The MLflow UI/tracking endpoint is reachable only through the intended private or secured route.
- Model artifacts and database rows survive container recreation.
- A new Git commit results in the expected ECR image tag and deployment.

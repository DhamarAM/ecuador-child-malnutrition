#!/bin/bash
# Build the image and deploy the API as a Cloud Run SERVICE behind IAP.
# Same image as the job; the service overrides the entrypoint to run uvicorn.
set -euo pipefail

GCP_PROJECT_ID=${GCP_PROJECT_ID:?Set GCP_PROJECT_ID}
GCP_REGION=${GCP_REGION:-us-central1}
IMAGE_NAME=child-malnutrition
SERVICE_NAME=child-malnutrition-api
GCP_SECRET_NAME=${GCP_SECRET_NAME:?Set GCP_SECRET_NAME}
SERVICE_ACCOUNT=${SERVICE_ACCOUNT:?Set SERVICE_ACCOUNT}
CLOUD_SQL_INSTANCE=${CLOUD_SQL_INSTANCE:?Set CLOUD_SQL_INSTANCE}
ENVIRONMENT=production
ARTIFACT_REGISTRY_REPO=child-malnutrition


gcloud config set project "$GCP_PROJECT_ID"
gcloud auth configure-docker "$GCP_REGION-docker.pkg.dev"
IMAGE_URI=$GCP_REGION-docker.pkg.dev/$GCP_PROJECT_ID/$ARTIFACT_REGISTRY_REPO/$IMAGE_NAME

gcloud artifacts repositories describe "$ARTIFACT_REGISTRY_REPO" --location="$GCP_REGION" >/dev/null 2>&1 || \
gcloud artifacts repositories create "$ARTIFACT_REGISTRY_REPO" \
  --repository-format=docker \
  --location="$GCP_REGION" \
  --description="Child malnutrition pipeline images"

# Anonymous access stays closed (--no-allow-unauthenticated) and traffic enters
# only through IAP (--iap); the API verifies the IAP-signed JWT on every request
# and maps the email to a role from ACCESS_ROLES. --max-instances also bounds the
# per-instance rate limit (src/api/helpers/security.py).
gcloud builds submit . --tag "$IMAGE_URI"
gcloud run deploy "$SERVICE_NAME" \
--image "$IMAGE_URI" \
--region "$GCP_REGION" \
--service-account "$SERVICE_ACCOUNT" \
--set-cloudsql-instances "$CLOUD_SQL_INSTANCE" \
--no-allow-unauthenticated \
--iap \
--command uvicorn \
--args=src.app:app,--host,0.0.0.0,--port,8080,--no-server-header,--timeout-graceful-shutdown,20 \
--memory 2Gi \
--cpu 1 \
--timeout 300 \
--port 8080 \
--min-instances 0 \
--max-instances 4 \
--set-env-vars \
ENVIRONMENT=$ENVIRONMENT,\
GCP_PROJECT_ID=$GCP_PROJECT_ID,\
GCP_SECRET_NAME=$GCP_SECRET_NAME

#!/bin/bash
# Build the image and deploy the pipeline as a Cloud Run JOB.
# A job runs to completion (no HTTP timeout): it executes `python -m src.job <task>`
# with the task passed at execution time, e.g.
#   gcloud run jobs execute $JOB_NAME --region $GCP_REGION --args=documents
set -euo pipefail

GCP_PROJECT_ID=${GCP_PROJECT_ID:?Set GCP_PROJECT_ID}
GCP_REGION=${GCP_REGION:-us-central1}
IMAGE_NAME=child-malnutrition
JOB_NAME=child-malnutrition-job
GCP_SECRET_NAME=${GCP_SECRET_NAME:?Set GCP_SECRET_NAME}
# Least-privilege runtime identity: storage object admin on the bucket,
# cloudsql.client, secretmanager.secretAccessor on this secret, aiplatform.user
SERVICE_ACCOUNT=${SERVICE_ACCOUNT:?Set SERVICE_ACCOUNT}
CLOUD_SQL_INSTANCE=${CLOUD_SQL_INSTANCE:?Set CLOUD_SQL_INSTANCE}
ENVIRONMENT=production
ARTIFACT_REGISTRY_REPO=child-malnutrition


gcloud config set project "$GCP_PROJECT_ID"
gcloud auth configure-docker "$GCP_REGION-docker.pkg.dev"
IMAGE_URI=$GCP_REGION-docker.pkg.dev/$GCP_PROJECT_ID/$ARTIFACT_REGISTRY_REPO/$IMAGE_NAME

# Create the project's own Artifact Registry repo if it doesn't exist yet.
gcloud artifacts repositories describe "$ARTIFACT_REGISTRY_REPO" --location="$GCP_REGION" >/dev/null 2>&1 || \
gcloud artifacts repositories create "$ARTIFACT_REGISTRY_REPO" \
  --repository-format=docker \
  --location="$GCP_REGION" \
  --description="Child malnutrition pipeline images"

# Only the 3 bootstrap vars are set; everything else (bucket, DB password, API
# keys, provider choice) lives in the JSON secret, loaded by src/utils/secret_manager.py.
gcloud builds submit . --tag "$IMAGE_URI"
gcloud run jobs deploy "$JOB_NAME" \
--image "$IMAGE_URI" \
--region "$GCP_REGION" \
--service-account "$SERVICE_ACCOUNT" \
--set-cloudsql-instances "$CLOUD_SQL_INSTANCE" \
--memory 4Gi \
--cpu 2 \
--task-timeout 3600 \
--max-retries 1 \
--set-env-vars \
ENVIRONMENT=$ENVIRONMENT,\
GCP_PROJECT_ID=$GCP_PROJECT_ID,\
GCP_SECRET_NAME=$GCP_SECRET_NAME

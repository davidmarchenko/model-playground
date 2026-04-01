#!/bin/bash
# Create GCS bucket for model outputs

PROJECT_ID="${GCP_PROJECT_ID:-your-gcp-project}"
BUCKET_NAME="${1:-model-playground-outputs}"
REGION="${GCP_REGION:-us-central1}"

echo "Creating GCS bucket: ${BUCKET_NAME}"

# Create bucket
gcloud storage buckets create "gs://${BUCKET_NAME}" \
    --project="${PROJECT_ID}" \
    --location="${REGION}" \
    --uniform-bucket-level-access \
    2>/dev/null || echo "Bucket may already exist"

# Make bucket publicly readable (for output URLs)
gcloud storage buckets add-iam-policy-binding "gs://${BUCKET_NAME}" \
    --member="allUsers" \
    --role="roles/storage.objectViewer"

echo ""
echo "Bucket ready: gs://${BUCKET_NAME}"
echo "Public URL format: https://storage.googleapis.com/${BUCKET_NAME}/..."

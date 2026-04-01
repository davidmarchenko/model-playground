#!/bin/bash
# Quick script to view Cloud Run logs

SERVICE_NAME="${1:-model-playground}"
REGION="${GCP_REGION:-us-central1}"

echo "Fetching logs for ${SERVICE_NAME}..."
echo "Press Ctrl+C to stop"
echo ""

gcloud run logs read --service ${SERVICE_NAME} --region ${REGION} --limit 100

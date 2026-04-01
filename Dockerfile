# Fast deploy image - just copies code onto pre-built base
# Build time: ~30 seconds (all packages already in base image)
#
# Prerequisites: Base image must be built first
#   cd base && ./build.sh

ARG BASE_IMAGE=us-central1-docker.pkg.dev/your-gcp-project/model-playground/model-playground-base:latest
FROM ${BASE_IMAGE}

# Copy application code only (packages already installed in base)
COPY models/ /app/models/
COPY server.py /app/
COPY models.yaml /app/

# Environment variables (MODEL_NAME set at deploy time)
ENV PORT=8080

CMD ["python", "-m", "uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8080"]

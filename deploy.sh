#!/bin/bash
set -e

# Deploy a model to Cloud Run with GPU
# Usage: ./deploy.sh [service-name] [model-name]

# Load .env file if it exists (for HF_TOKEN, etc.)
if [ -f .env ]; then
    export $(grep -v '^#' .env | xargs)
fi

# Configuration
PROJECT_ID="${GCP_PROJECT_ID:-your-gcp-project}"
REGION="${GCP_REGION:-us-central1}"
SERVICE_NAME="${1:-model-playground}"
MODEL_NAME="${2:-depth-anything-3}"
GPU_TYPE="${GPU_TYPE:-nvidia-l4}"
REPO_NAME="model-playground"
BASE_IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO_NAME}/model-playground-base:latest"

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m'

# Help
if [ "$1" == "--help" ] || [ "$1" == "-h" ]; then
    echo "Deploy models to Cloud Run with GPU"
    echo ""
    echo "Usage: ./deploy.sh [service-name] [model-name]"
    echo ""
    echo "Arguments:"
    echo "  service-name    Cloud Run service name (default: model-playground)"
    echo "  model-name      Model to deploy (default: depth-anything-3)"
    echo ""
    echo "Environment variables:"
    echo "  HF_TOKEN        HuggingFace API token (required for most models)"
    echo "  GPU_TYPE        GPU type: nvidia-l4 (default) or nvidia-h100-80gb"
    echo "  GCP_PROJECT_ID  GCP project (default: your-gcp-project)"
    echo "  GCP_REGION      GCP region (default: us-central1)"
    echo ""
    echo "Examples:"
    echo "  ./deploy.sh                                # Deploy depth-anything-3"
    echo "  ./deploy.sh sam segment-anything-2         # Deploy different model"
    echo "  GPU_TYPE=nvidia-h100-80gb ./deploy.sh      # Use H100 GPU"
    echo ""
    echo "Available models (from models.yaml):"
    python3 -c "
import yaml
with open('models.yaml') as f:
    config = yaml.safe_load(f)
for name in config.get('models', {}):
    print(f'  - {name}')
" 2>/dev/null || echo "  (install pyyaml to list models)"
    echo ""
    exit 0
fi

# Validate model exists in models.yaml
echo -e "${YELLOW}Validating model...${NC}"
if command -v python3 &> /dev/null && python3 -c "import yaml" 2>/dev/null; then
    # pyyaml available - do proper validation
    if ! python3 -c "
import yaml
with open('models.yaml') as f:
    config = yaml.safe_load(f)
if '${MODEL_NAME}' not in config.get('models', {}):
    available = ', '.join(config.get('models', {}).keys())
    print(f'Error: Model \"${MODEL_NAME}\" not found in models.yaml')
    print(f'Available: {available}')
    exit(1)
print('Model found: ${MODEL_NAME}')
"; then
        echo -e "${RED}Model '${MODEL_NAME}' not found. Add it first with:${NC}"
        echo "  ./add-model.sh ${MODEL_NAME} '<pip-package>'"
        exit 1
    fi
else
    # No pyyaml - fall back to grep
    if grep -q "^  ${MODEL_NAME}:" models.yaml; then
        echo "Model found: ${MODEL_NAME}"
    else
        echo -e "${RED}Model '${MODEL_NAME}' not found in models.yaml${NC}"
        echo "Add it first with: ./add-model.sh ${MODEL_NAME} '<pip-package>'"
        exit 1
    fi
fi

echo -e "${CYAN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo -e "${CYAN}  Deploying: ${SERVICE_NAME}${NC}"
echo -e "${CYAN}  Model:     ${MODEL_NAME}${NC}"
echo -e "${CYAN}  GPU:       ${GPU_TYPE}${NC}"
echo -e "${CYAN}  Project:   ${PROJECT_ID}${NC}"
echo -e "${CYAN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo ""

# Check gcloud auth
if ! gcloud auth print-identity-token &> /dev/null; then
    echo -e "${RED}Not authenticated. Run: gcloud auth login${NC}"
    exit 1
fi

# Set project
gcloud config set project ${PROJECT_ID} --quiet

# Enable APIs
gcloud services enable run.googleapis.com artifactregistry.googleapis.com cloudbuild.googleapis.com --quiet

# Create Artifact Registry repo if needed
if ! gcloud artifacts repositories describe ${REPO_NAME} --location=${REGION} &> /dev/null 2>&1; then
    echo "Creating Artifact Registry repository..."
    gcloud artifacts repositories create ${REPO_NAME} \
        --repository-format=docker \
        --location=${REGION}
fi

# Check for base image
echo -e "${YELLOW}Checking for base image...${NC}"
if gcloud artifacts docker images describe ${BASE_IMAGE} &> /dev/null 2>&1; then
    echo -e "${GREEN}✓ Base image found - fast deploy (~30 sec)${NC}"
    USE_STANDALONE=false
else
    echo -e "${YELLOW}⚠ Base image not found - using standalone build (~10 min)${NC}"
    echo "  Tip: Run 'cd base && ./build.sh' for faster future deploys"
    USE_STANDALONE=true
fi

# Build image
IMAGE_URI="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO_NAME}/${SERVICE_NAME}:latest"

echo ""
echo -e "${YELLOW}Building image...${NC}"

if [ "$USE_STANDALONE" = true ]; then
    cp Dockerfile Dockerfile.fast.bak 2>/dev/null || true
    cp Dockerfile.standalone Dockerfile
    trap "mv Dockerfile.fast.bak Dockerfile 2>/dev/null || true" EXIT
fi

if [ "${LOCAL_BUILD:-false}" = "true" ]; then
    echo -e "${YELLOW}Building locally + pushing (fastest for code-only changes)...${NC}"
    docker build -t ${IMAGE_URI} . --quiet && \
    docker push ${IMAGE_URI} --quiet
else
    gcloud builds submit --tag ${IMAGE_URI} . --quiet
fi

# Configure resources based on GPU
if [ "$GPU_TYPE" == "nvidia-h100-80gb" ]; then
    MEMORY="64Gi"
    CPU="8"
else
    MEMORY="32Gi"
    CPU="8"
fi

# Build environment variables (HF_TOKEN is managed as a secret, not plain env var)
GCS_BUCKET="${GCS_BUCKET:-model-playground-outputs}"
ENV_VARS="MODEL_NAME=${MODEL_NAME},GPU_TYPE=${GPU_TYPE},PYTHONUNBUFFERED=1,GCS_BUCKET=${GCS_BUCKET},GCS_ENABLED=true"

# Warn about H100 cost
if [ "$GPU_TYPE" == "nvidia-h100-80gb" ]; then
    echo ""
    echo -e "${RED}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo -e "${RED}  ⚠️  WARNING: H100 GPU costs ~\$7/hour while running${NC}"
    echo -e "${RED}  Remember to check ./playground stats for cost tracking${NC}"
    echo -e "${RED}  Service scales to zero when idle (no cost)${NC}"
    echo -e "${RED}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo ""
    read -p "Continue with H100? (y/N) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        echo "Cancelled. Use L4 (default) with: ./deploy.sh"
        exit 1
    fi
fi

# Deploy
echo ""
echo -e "${YELLOW}Deploying to Cloud Run...${NC}"
gcloud run deploy ${SERVICE_NAME} \
    --image ${IMAGE_URI} \
    --region ${REGION} \
    --platform managed \
    --gpu 1 \
    --gpu-type ${GPU_TYPE} \
    --no-gpu-zonal-redundancy \
    --cpu ${CPU} \
    --memory ${MEMORY} \
    --timeout 600 \
    --concurrency 1 \
    --no-cpu-throttling \
    --update-env-vars "${ENV_VARS}" \
    --update-secrets "HF_TOKEN=hf-token:latest" \
    --allow-unauthenticated \
    --max-instances 1 \
    --min-instances 0 \
    --quiet

# Get service URL
SERVICE_URL=$(gcloud run services describe ${SERVICE_NAME} --region ${REGION} --format 'value(status.url)')

echo ""
echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo -e "${GREEN}  ✓ Deployment complete!${NC}"
echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo ""
echo "Service URL: ${SERVICE_URL}"
echo ""
echo "Quick test:"
echo "  curl ${SERVICE_URL}/health"
echo ""
echo "Run inference:"
echo "  ./playground run https://picsum.photos/400/300"

# Optional: Auto-warmup to avoid cold start on first request
if [ "${AUTO_WARMUP:-true}" == "true" ]; then
    echo ""
    echo -e "${YELLOW}Warming up model (this avoids cold start on first request)...${NC}"
    curl -s -X POST "${SERVICE_URL}/warmup" > /dev/null 2>&1 &
    WARMUP_PID=$!

    # Don't wait forever - just kick it off
    sleep 2
    if kill -0 $WARMUP_PID 2>/dev/null; then
        echo "Warmup started in background. Model will be ready in ~30-60s."
        echo "Check status: ./playground status"
    else
        wait $WARMUP_PID 2>/dev/null
        echo -e "${GREEN}Model warmed up and ready!${NC}"
    fi
fi
echo ""
echo "View logs:"
echo "  ./logs.sh ${SERVICE_NAME}"

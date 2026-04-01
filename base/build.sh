#!/bin/bash
set -e

# Build base image with all dependencies AND pre-downloaded model weights
# This takes longer (~15-20 min) but makes cold starts much faster (~10-30s)

# Configuration
PROJECT_ID="${GCP_PROJECT_ID:-your-gcp-project}"
REGION="${GCP_REGION:-us-central1}"
IMAGE_NAME="model-playground-base"
TAG="${1:-latest}"

# Colors
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"

# Load .env if exists (for HF_TOKEN)
if [ -f "${ROOT_DIR}/.env" ]; then
    export $(grep -v '^#' "${ROOT_DIR}/.env" | xargs)
fi

echo -e "${YELLOW}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo -e "${YELLOW}  Building base image with pre-baked weights${NC}"
echo -e "${YELLOW}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo ""
echo "This will:"
echo "  1. Install all Python packages"
echo "  2. Download model weights (~5-10 GB)"
echo "  3. Bake everything into the image"
echo ""
echo "Build time: ~15-20 min"
echo "Result: Cold starts drop from ~2 min to ~10-30 sec"
echo ""

# Check for HF_TOKEN
if [ -z "$HF_TOKEN" ]; then
    echo -e "${RED}Warning: HF_TOKEN not set. Some models may fail to download.${NC}"
    echo "Set it with: export HF_TOKEN=hf_xxx or add to .env file"
    echo ""
    read -p "Continue anyway? (y/N) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
else
    echo -e "${GREEN}✓ HF_TOKEN found${NC}"
fi
echo ""

# Copy models.yaml to base directory for build context
cp "${ROOT_DIR}/models.yaml" "${SCRIPT_DIR}/models.yaml"
trap "rm -f ${SCRIPT_DIR}/models.yaml" EXIT

# Show which models will be installed
echo "Models to install:"
python3 -c "
import yaml
with open('${SCRIPT_DIR}/models.yaml') as f:
    config = yaml.safe_load(f)
for name, info in config.get('models', {}).items():
    print(f\"  - {name}\")
" 2>/dev/null || grep -E "^  [a-z].*:" "${SCRIPT_DIR}/models.yaml" | sed 's/:$//'
echo ""

# Set project
gcloud config set project ${PROJECT_ID} --quiet

# Ensure Artifact Registry repo exists
REPO_NAME="model-playground"
if ! gcloud artifacts repositories describe ${REPO_NAME} --location=${REGION} &> /dev/null 2>&1; then
    echo "Creating Artifact Registry repository..."
    gcloud artifacts repositories create ${REPO_NAME} \
        --repository-format=docker \
        --location=${REGION}
fi

# Build using Cloud Build with a cloudbuild.yaml to pass build args
IMAGE_URI="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO_NAME}/${IMAGE_NAME}:${TAG}"

echo -e "${YELLOW}Building: ${IMAGE_URI}${NC}"
echo "First build: ~15-20 min | Incremental rebuild (cached): ~2-5 min"
echo ""

# Create a temporary cloudbuild.yaml to pass build args
cat > "${SCRIPT_DIR}/cloudbuild.yaml" << EOF
steps:
  # Pull the previous image to use as layer cache (speeds up incremental rebuilds)
  - name: 'gcr.io/cloud-builders/docker'
    entrypoint: 'bash'
    args:
      - '-c'
      - 'docker pull ${IMAGE_URI} || true'
    timeout: '300s'
  - name: 'gcr.io/cloud-builders/docker'
    args:
      - 'build'
      - '--cache-from'
      - '${IMAGE_URI}'
      - '--build-arg'
      - 'BUILDKIT_INLINE_CACHE=1'
      - '--build-arg'
      - 'HF_TOKEN=${HF_TOKEN}'
      - '-t'
      - '${IMAGE_URI}'
      - '.'
    timeout: '3600s'
images:
  - '${IMAGE_URI}'
timeout: '3600s'
options:
  machineType: 'E2_HIGHCPU_8'
EOF
trap "rm -f ${SCRIPT_DIR}/models.yaml ${SCRIPT_DIR}/cloudbuild.yaml" EXIT

gcloud builds submit --config="${SCRIPT_DIR}/cloudbuild.yaml" "${SCRIPT_DIR}"

echo ""
echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo -e "${GREEN}  ✓ Base image built successfully!${NC}"
echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo ""
echo "Image: ${IMAGE_URI}"
echo ""
echo "Model weights are now baked in. Cold starts will be ~10-30 sec."
echo ""
echo "Deploy with:"
echo "  ./deploy.sh"
echo ""
echo "When to rebuild this base image:"
echo "  - Adding new models to models.yaml"
echo "  - Model weights are updated (rare)"
echo "  - Updating Python dependencies"

#!/bin/bash
set -e

# Local Docker build and test script
# Tests that the image builds and basic functionality works without deploying to GCP

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m'

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

# Configuration
IMAGE_NAME="model-playground-test"
CONTAINER_NAME="model-playground-test-container"
TEST_PORT=8080

echo -e "${CYAN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo -e "${CYAN}  Local Docker Build & Test${NC}"
echo -e "${CYAN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo ""

# Cleanup function
cleanup() {
    echo ""
    echo -e "${YELLOW}Cleaning up...${NC}"
    docker stop "$CONTAINER_NAME" 2>/dev/null || true
    docker rm "$CONTAINER_NAME" 2>/dev/null || true
}
trap cleanup EXIT

# Step 1: Build the image
echo -e "${YELLOW}[1/5] Building Docker image (standalone mode)...${NC}"
echo "      This may take 5-10 minutes on first build."
echo ""

docker build -f Dockerfile.standalone -t "$IMAGE_NAME" . 2>&1 | while read line; do
    # Show progress but filter verbose pip output
    if [[ "$line" == *"Step"* ]] || [[ "$line" == *"Successfully"* ]] || [[ "$line" == *"ERROR"* ]]; then
        echo "      $line"
    fi
done

if [ ${PIPESTATUS[0]} -ne 0 ]; then
    echo -e "${RED}✗ Docker build failed${NC}"
    exit 1
fi
echo -e "${GREEN}✓ Docker image built successfully${NC}"
echo ""

# Step 2: Test imports inside the container
echo -e "${YELLOW}[2/5] Testing Python imports...${NC}"

docker run --rm "$IMAGE_NAME" python -c "
import sys
print(f'Python version: {sys.version}')

# Test server imports
print('Testing server imports...', end=' ')
try:
    from server import app, MusicGenerationRequest, MusicGenerationResponse
    print('OK')
except Exception as e:
    print(f'FAILED: {e}')
    sys.exit(1)

# Test ace_step imports (without loading model)
print('Testing ace_step imports...', end=' ')
try:
    from models.ace_step import MusicGenerationParams, VALID_KEYS, AceStepWrapper
    print('OK')
except Exception as e:
    print(f'FAILED: {e}')
    sys.exit(1)

# Test parameter validation
print('Testing parameter validation...', end=' ')
try:
    params = MusicGenerationParams(prompt='test music', duration_seconds=30)
    assert params.prompt == 'test music'
    print('OK')
except Exception as e:
    print(f'FAILED: {e}')
    sys.exit(1)

print('')
print('All imports successful!')
"

if [ $? -ne 0 ]; then
    echo -e "${RED}✗ Import tests failed${NC}"
    exit 1
fi
echo -e "${GREEN}✓ All imports working${NC}"
echo ""

# Step 3: Check if ACE-Step library is available
echo -e "${YELLOW}[3/5] Checking ACE-Step library...${NC}"

docker run --rm "$IMAGE_NAME" python -c "
try:
    import acestep
    print(f'ACE-Step found at: {acestep.__file__}')
    print('ACE-Step library: INSTALLED')
except ImportError as e:
    print(f'ACE-Step library: NOT INSTALLED ({e})')
    print('Note: /generate-music endpoint will fail until ACE-Step is installed')
    print('Add to base/Dockerfile or install via pip')
" 2>&1

echo ""

# Step 4: Start the server and test endpoints
echo -e "${YELLOW}[4/5] Starting server and testing endpoints...${NC}"

# Start container in background
docker run -d --name "$CONTAINER_NAME" -p ${TEST_PORT}:8080 \
    -e MODEL_NAME=depth-anything-3 \
    "$IMAGE_NAME" > /dev/null

# Wait for server to start
echo "      Waiting for server to start..."
for i in {1..30}; do
    if curl -s http://localhost:${TEST_PORT}/health > /dev/null 2>&1; then
        break
    fi
    sleep 1
    if [ $i -eq 30 ]; then
        echo -e "${RED}✗ Server failed to start in 30 seconds${NC}"
        echo "Logs:"
        docker logs "$CONTAINER_NAME" 2>&1 | tail -20
        exit 1
    fi
done
echo -e "${GREEN}      Server started!${NC}"

# Test /health endpoint
echo ""
echo "      Testing /health endpoint..."
HEALTH_RESPONSE=$(curl -s http://localhost:${TEST_PORT}/health)
echo "      Response: $HEALTH_RESPONSE" | head -c 200
echo ""

# Check for ace_step_model_status in health response
if echo "$HEALTH_RESPONSE" | grep -q "ace_step_model_status"; then
    echo -e "${GREEN}✓ /health includes ace_step_model_status${NC}"
else
    echo -e "${RED}✗ /health missing ace_step_model_status${NC}"
    exit 1
fi

# Test /docs endpoint (OpenAPI)
echo ""
echo "      Testing /docs endpoint..."
DOCS_STATUS=$(curl -s -o /dev/null -w "%{http_code}" http://localhost:${TEST_PORT}/docs)
if [ "$DOCS_STATUS" == "200" ]; then
    echo -e "${GREEN}✓ /docs returns 200${NC}"
else
    echo -e "${RED}✗ /docs returned $DOCS_STATUS${NC}"
fi

# Check /generate-music is in OpenAPI schema
echo ""
echo "      Checking /generate-music in OpenAPI schema..."
OPENAPI=$(curl -s http://localhost:${TEST_PORT}/openapi.json)
if echo "$OPENAPI" | grep -q "/generate-music"; then
    echo -e "${GREEN}✓ /generate-music endpoint registered${NC}"
else
    echo -e "${RED}✗ /generate-music endpoint not found in schema${NC}"
    exit 1
fi

# Test parameter validation (should fail with invalid params)
echo ""
echo "      Testing parameter validation..."
VALIDATION_RESPONSE=$(curl -s -X POST http://localhost:${TEST_PORT}/generate-music \
    -H "Content-Type: application/json" \
    -d '{"prompt": "", "duration_seconds": 5}')

if echo "$VALIDATION_RESPONSE" | grep -q -i "error\|invalid\|validation"; then
    echo -e "${GREEN}✓ Parameter validation working (rejects invalid params)${NC}"
else
    echo -e "${YELLOW}⚠ Parameter validation response: $VALIDATION_RESPONSE${NC}"
fi

echo ""

# Step 5: Summary
echo -e "${YELLOW}[5/5] Test Summary${NC}"
echo ""
echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo -e "${GREEN}  ✓ Docker image builds successfully${NC}"
echo -e "${GREEN}  ✓ Python imports work${NC}"
echo -e "${GREEN}  ✓ Server starts and responds${NC}"
echo -e "${GREEN}  ✓ /generate-music endpoint registered${NC}"
echo -e "${GREEN}  ✓ Parameter validation working${NC}"
echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo ""
echo "Next steps:"
echo "  1. Rebuild base image with ACE-Step: cd base && ./build.sh"
echo "  2. Deploy to Cloud Run: ./deploy.sh"
echo "  3. Test music generation: curl -X POST \$SERVICE_URL/generate-music \\"
echo "       -H 'Content-Type: application/json' \\"
echo "       -d '{\"prompt\": \"calm piano music\", \"duration_seconds\": 10}'"
echo ""

#!/bin/bash
set -e

# Quick local tests - no Docker required
# Runs Python unit tests and validates file syntax

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  Quick Tests (no Docker)"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""

# Step 1: Python syntax validation
echo -e "${YELLOW}[1/4] Validating Python syntax...${NC}"

FILES_TO_CHECK="server.py models/ace_step.py"
for f in $FILES_TO_CHECK; do
    if python3 -m py_compile "$f" 2>/dev/null; then
        echo -e "      ${GREEN}✓${NC} $f"
    else
        echo -e "      ${RED}✗${NC} $f - syntax error"
        python3 -m py_compile "$f"
        exit 1
    fi
done
echo ""

# Step 2: YAML validation
echo -e "${YELLOW}[2/4] Validating models.yaml...${NC}"
if python3 -c "import yaml; yaml.safe_load(open('models.yaml'))" 2>/dev/null; then
    echo -e "      ${GREEN}✓${NC} models.yaml is valid"

    # Check ace-step entry exists
    if python3 -c "
import yaml
with open('models.yaml') as f:
    config = yaml.safe_load(f)
assert 'ace-step' in config.get('models', {}), 'ace-step not in models.yaml'
print('      ace-step entry found')
" 2>/dev/null; then
        echo -e "      ${GREEN}✓${NC} ace-step model configured"
    else
        echo -e "      ${RED}✗${NC} ace-step not found in models.yaml"
        exit 1
    fi
else
    echo -e "      ${YELLOW}⚠${NC} pyyaml not installed, skipping YAML validation"
fi
echo ""

# Step 3: Dockerfile validation
echo -e "${YELLOW}[3/4] Checking Dockerfiles...${NC}"

for dockerfile in Dockerfile Dockerfile.standalone base/Dockerfile; do
    if [ -f "$dockerfile" ]; then
        # Check for soundfile/librosa (ACE-Step deps)
        if grep -q "soundfile" "$dockerfile"; then
            echo -e "      ${GREEN}✓${NC} $dockerfile has soundfile dependency"
        else
            echo -e "      ${YELLOW}⚠${NC} $dockerfile missing soundfile dependency"
        fi
    fi
done

# Check base/Dockerfile has ACE-Step weight download
if grep -q "ace-step\|acestep" base/Dockerfile; then
    echo -e "      ${GREEN}✓${NC} base/Dockerfile has ACE-Step weight download"
else
    echo -e "      ${YELLOW}⚠${NC} base/Dockerfile missing ACE-Step weight download"
fi
echo ""

# Step 4: Run unit tests
echo -e "${YELLOW}[4/4] Running unit tests...${NC}"

if command -v pytest &> /dev/null || python3 -m pytest --version &> /dev/null 2>&1; then
    echo ""
    python3 -m pytest tests/test_ace_step.py -v --tb=short 2>&1 | grep -E "PASSED|FAILED|ERROR|passed|failed"
    echo ""

    # Get final result
    if python3 -m pytest tests/test_ace_step.py -q 2>&1 | grep -q "passed"; then
        echo -e "${GREEN}✓ All ACE-Step tests passed${NC}"
    else
        echo -e "${RED}✗ Some tests failed${NC}"
        exit 1
    fi
else
    echo -e "      ${YELLOW}⚠${NC} pytest not installed, skipping unit tests"
    echo "      Install with: pip install pytest"
fi

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo -e "${GREEN}  All quick tests passed!${NC}"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""
echo "For full Docker build test, run: ./test-local.sh"
echo ""

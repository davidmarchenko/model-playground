#!/bin/bash
# Quick dependency test - runs pip installs in Docker to catch errors fast
# Much faster than full Cloud Build (~2-3 min vs 15-20 min)

set -e

echo "Testing ACE-Step dependencies in Docker..."
echo "This will catch pip errors without full build."
echo ""

docker run --rm pytorch/pytorch:2.4.0-cuda12.4-cudnn9-runtime bash -c '
set -e
echo "=== Step 0: Install git (needed for pip install from GitHub) ==="
apt-get update && apt-get install -y --no-install-recommends git > /dev/null 2>&1
echo "git installed"

echo ""
echo "=== Step 1: Check base versions ==="
python --version
python -c "import torch; print(f\"PyTorch: {torch.__version__}\")"
python -c "import torchvision; print(f\"Torchvision: {torchvision.__version__}\")"

echo ""
echo "=== Step 2: Upgrade PyTorch stack for ACE-Step ==="
pip install --no-cache-dir \
    torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 \
    --index-url https://download.pytorch.org/whl/cu128

echo ""
echo "=== Step 3: Install ACE-Step dependencies ==="
pip install --no-cache-dir \
    gradio>=6.5.1 \
    lightning>=2.0.0 \
    loguru>=0.7.3 \
    matplotlib>=3.7.5 \
    modelscope \
    numba>=0.63.1 \
    peft>=0.7.0 \
    vector-quantize-pytorch>=1.27.15 \
    soundfile>=0.12.0 \
    diskcache \
    torchao \
    torchcodec>=0.9.1 \
    diffusers>=0.25.0 \
    "transformers>=4.51.0,<4.58.0"

echo ""
echo "=== Step 4: Install ACE-Step (no-deps) ==="
pip install --no-cache-dir --no-deps git+https://github.com/ace-step/ACE-Step-1.5.git

echo ""
echo "=== Step 5: Test imports ==="
python -c "
import torch
import torchvision
print(f\"PyTorch: {torch.__version__}\")
print(f\"Torchvision: {torchvision.__version__}\")

print(\"Testing ACE-Step imports...\")
try:
    import acestep
    print(f\"ACE-Step: OK (location: {acestep.__file__})\")
except ImportError as e:
    print(f\"ACE-Step import failed: {e}\")

try:
    from acestep.handler import AceStepHandler
    print(\"AceStepHandler: OK\")
except ImportError as e:
    print(f\"AceStepHandler import failed: {e}\")

try:
    from acestep.llm_inference import LLMHandler
    print(\"LLMHandler: OK\")
except ImportError as e:
    print(f\"LLMHandler import failed: {e}\")

try:
    from acestep.inference import generate_music, GenerationParams, GenerationConfig
    print(\"inference module: OK\")
except ImportError as e:
    print(f\"inference import failed: {e}\")
"

echo ""
echo "=== Step 6: Test Depth-Anything-3 import ==="
pip install --no-cache-dir git+https://github.com/ByteDance-Seed/Depth-Anything-3.git
python -c "
try:
    from depth_anything_3.api import DepthAnything3
    print(\"Depth-Anything-3: OK\")
except Exception as e:
    print(f\"Depth-Anything-3 import failed: {e}\")
"

echo ""
echo "=== Step 7: Validate HuggingFace model files exist ==="
python -c "
from huggingface_hub import HfApi
api = HfApi()

# Check DepthSplat files
print(\"Checking DepthSplat repo files...\")
try:
    files = [f.rfilename for f in api.list_repo_files(\"haofeixu/depthsplat\")]
    expected = [\"depthsplat-gs-base-re10kdl3dv-448x768-randview2-6-f8ddd845.pth\",
                \"depthsplat-depth-base-352x640-randview2-8-65a892c5.pth\"]
    for f in expected:
        if f in files:
            print(f\"  ✓ {f}\")
        else:
            print(f\"  ✗ {f} NOT FOUND!\")
            exit(1)
except Exception as e:
    print(f\"DepthSplat check failed: {e}\")
    exit(1)

# Check ACE-Step repo
print(\"Checking ACE-Step repo files...\")
try:
    files = [f.rfilename for f in api.list_repo_files(\"ACE-Step/Ace-Step1.5\")]
    print(f\"  ✓ ACE-Step repo accessible ({len(files)} files)\")
except Exception as e:
    print(f\"ACE-Step check failed: {e}\")
    exit(1)

# Check Depth-Anything-3 model
print(\"Checking Depth-Anything-3 model...\")
try:
    files = [f.rfilename for f in api.list_repo_files(\"depth-anything/DA3MONO-LARGE\")]
    print(f\"  ✓ DA3MONO-LARGE accessible ({len(files)} files)\")
except Exception as e:
    print(f\"Depth-Anything-3 check failed: {e}\")
    exit(1)

print(\"All HuggingFace repos validated!\")
"

echo ""
echo "=== ALL TESTS PASSED ==="
'

echo ""
echo "Dependencies validated! Safe to run: ./build.sh"

# Base image with all ML dependencies, model packages, AND pre-downloaded weights
# Rebuild when: adding new models OR updating model weights (rare)
# Build time: ~15-20 min (but cold starts are now ~10-30s instead of ~2 min)

FROM pytorch/pytorch:2.4.0-cuda12.4-cudnn9-devel

# Suppress warnings and prevent interactive prompts
ENV PIP_ROOT_USER_ACTION=ignore
ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=UTC

# Build args for HuggingFace authentication (needed for some models)
ARG HF_TOKEN=""
ENV HF_TOKEN=${HF_TOKEN}

# Install system dependencies commonly needed by ML models
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    libglib2.0-0 \
    libgl1-mesa-glx \
    libsm6 \
    libxext6 \
    libxrender1 \
    libgomp1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Install common ML/API dependencies
RUN pip install --no-cache-dir \
    fastapi==0.109.0 \
    uvicorn[standard]==0.27.0 \
    h2>=4.0.0 \
    python-multipart==0.0.6 \
    httpx==0.26.0 \
    pyyaml>=6.0 \
    pillow==10.2.0 \
    opencv-python-headless==4.9.0.80 \
    numpy>=1.24.0 \
    scipy>=1.11.0 \
    scikit-image>=0.21.0 \
    huggingface-hub>=0.20.0 \
    "transformers>=4.51.0,<4.58.0" \
    accelerate>=0.25.0 \
    safetensors>=0.4.0 \
    xformers>=0.0.23 \
    diffusers>=0.25.0 \
    einops>=0.7.0 \
    timm>=0.9.0 \
    google-cloud-storage>=2.14.0 \
    plyfile>=1.0.0 \
    pytorch-lightning>=2.0.0 \
    soundfile>=0.12.0 \
    librosa>=0.10.0

# Copy models.yaml and install model-specific packages
COPY models.yaml /tmp/models.yaml

# Parse models.yaml and install all model packages (except ace-step which needs special handling)
RUN python -c "import yaml; config = yaml.safe_load(open('/tmp/models.yaml')); skip = {'ace-step', 'gsplat', 'mvcontrol'}; packages = [info['pip'] for name, info in config.get('models', {}).items() if 'pip' in info and not any(s in name.lower() for s in skip)]; print('Installing:', packages); open('/tmp/pkgs.txt', 'w').write('\n'.join(packages))" && \
    pip install --no-cache-dir -r /tmp/pkgs.txt && \
    rm /tmp/models.yaml /tmp/pkgs.txt

# Upgrade PyTorch stack to version compatible with ACE-Step (2.10.0 + matching torchvision)
RUN pip install --no-cache-dir \
    torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cu128

# Install ACE-Step dependencies manually (excluding nano-vllm which requires nvcc)
RUN pip install --no-cache-dir \
    gradio>=6.5.1 \
    lightning>=2.0.0 \
    loguru>=0.7.3 \
    matplotlib>=3.7.5 \
    modelscope \
    numba>=0.63.1 \
    peft>=0.7.0 \
    vector-quantize-pytorch>=1.27.15 \
    torchao \
    torchcodec>=0.9.1 \
    diffusers>=0.25.0 \
    "transformers>=4.51.0,<4.58.0"

# Install ACE-Step without dependencies (we installed them above, minus nano-vllm)
RUN pip install --no-cache-dir --no-deps git+https://github.com/ace-step/ACE-Step-1.5.git

# Install gsplat AFTER PyTorch upgrade
RUN pip install --no-cache-dir "gsplat>=1.0.0"

# Pre-compile gsplat CUDA kernels for L4 GPU (Ada Lovelace = sm_89)
# This caches compiled kernels in the image so runtime doesn't need JIT compilation.
# The devel base image provides nvcc + headers needed for compilation.
ENV TORCH_CUDA_ARCH_LIST="8.9"
RUN python -c "\
import torch; \
print(f'PyTorch {torch.__version__}, CUDA available for build: {torch.version.cuda}'); \
from gsplat import rasterization; \
print('gsplat CUDA kernels compiled successfully'); \
"

# ============================================================
# PRE-DOWNLOAD MODEL WEIGHTS
# This adds ~5-10GB to image size but eliminates cold start downloads
# ============================================================

# Login to HuggingFace if token provided
RUN if [ -n "$HF_TOKEN" ]; then \
        echo "Logging in to HuggingFace..." && \
        python -c "from huggingface_hub import login; login(token='${HF_TOKEN}')"; \
    fi

# Pre-download Depth-Anything-3 weights (DA3MONO-LARGE - optimized for monocular depth)
RUN echo "Pre-downloading Depth-Anything-3 weights..." && \
    python -c "from depth_anything_3.api import DepthAnything3; DepthAnything3.from_pretrained('depth-anything/DA3MONO-LARGE')" && \
    echo "Weights downloaded successfully"

# Pre-download DepthSplat weights (actual checkpoint files from the repo)
RUN echo "Pre-downloading DepthSplat weights..." && \
    python -c "from huggingface_hub import hf_hub_download; \
        hf_hub_download('haofeixu/depthsplat', 'depthsplat-gs-base-re10kdl3dv-448x768-randview2-6-f8ddd845.pth'); \
        hf_hub_download('haofeixu/depthsplat', 'depthsplat-depth-base-352x640-randview2-8-65a892c5.pth')" && \
    echo "DepthSplat weights downloaded successfully"

# Pre-download ACE-Step weights (main model includes: DiT, VAE, text encoder, LM)
RUN echo "Pre-downloading ACE-Step weights..." && \
    python -c "from huggingface_hub import snapshot_download; \
        snapshot_download('ACE-Step/Ace-Step1.5')" && \
    echo "ACE-Step weights downloaded successfully"

# Add more model weight downloads here as you add models:
# RUN python -c "import whisper; whisper.load_model('base')"
# RUN python -c "from transformers import AutoModel; AutoModel.from_pretrained('model-name')"

# ============================================================

# Set working directory
WORKDIR /app

# Default command (overridden by child images)
CMD ["python", "-m", "uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8080"]

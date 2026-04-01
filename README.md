# Model Playground

![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg) ![Python 3.10+](https://img.shields.io/badge/Python-3.10+-green.svg)

Deploy open-source ML models with GPU support in minutes. Model Playground is a config-driven system that makes it easy to run models like depth estimators, 3D generators, and music generators on Cloud Run (Google's serverless container platform with GPU support).

**Designed for rapid experimentation** — add models to a config file, write a small wrapper, deploy instantly.

## Supported Models

| Model | Type | Description |
|-------|------|-------------|
| Depth Anything 3 | Depth estimation | Monocular depth maps from any image |
| DepthSplat | 3D generation | Gaussian Splats (a 3D point-cloud format for real-time rendering) from images + depth |
| RI3D | 3D repair | Repair and inpaint artifacts in 3D-rendered views |
| MVControl | Multi-view generation | ControlNet-conditioned multi-view consistent images |
| ACE-Step 1.5 | Music generation | Text-to-music with optional lyrics and vocals |

For detailed usage of RI3D, MVControl, and Music Generation, see **[docs/models.md](docs/models.md)**.

## Quick Start

```bash
# First time setup: add your HuggingFace token to .env
echo "HF_TOKEN=hf_your_token_here" > .env

# Deploy (uses token from .env automatically)
./deploy.sh

# Run inference
./playground run https://picsum.photos/400/300

# See available parameters
./playground params
```

## Easy CLI

The `./playground` command provides a simple interface:

```bash
# Run inference on an image
./playground run https://picsum.photos/400/300

# With parameters (run './playground params' to see options)
./playground run https://picsum.photos/400/300 --colormap plasma
./playground run https://picsum.photos/400/300 --colormap viridis --invert

# Save to specific file
./playground run https://picsum.photos/400/300 -o my_result.png

# Other commands
./playground params      # Show available model parameters
./playground status      # Check if service is running
./playground outputs     # Open results folder
./playground help        # Show all commands
```

## How It Works

```
┌─────────────────────────────────────────────────────────────┐
│  models.yaml         - Single source of truth for models    │
│  models/*.py         - Small wrapper for each model         │
│  base image          - All packages pre-installed           │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│  ./deploy.sh service-name model-name                        │
│  → Instant deploy (~30 sec) if base image exists            │
└─────────────────────────────────────────────────────────────┘
```

## Adding a New Model

### 1. Add the model

```bash
./add-model.sh whisper 'openai-whisper' 'Speech to text'
```

This:
- Adds entry to `models.yaml`
- Creates wrapper template at `models/whisper.py`
- Updates `models/__init__.py`

### 2. Implement the wrapper

Edit `models/whisper.py` - implement three things:

```python
from typing import Any, Dict, List

@register_model("whisper")
class WhisperModel(BaseModel):

    @property
    def name(self) -> str:
        return "Whisper"

    @property
    def parameters(self) -> List[Dict[str, Any]]:
        """Declare parameters for CLI discovery (optional but recommended)"""
        return [
            {"name": "language", "type": "str", "default": "en",
             "choices": ["en", "es", "fr", "de"], "description": "Target language"},
            {"name": "task", "type": "str", "default": "transcribe",
             "choices": ["transcribe", "translate"], "description": "Task to perform"},
        ]

    def load(self) -> None:
        """Load your model"""
        self.model = whisper.load_model("base")

    def predict(self, image: Image.Image, language="en", task="transcribe", **kwargs) -> Any:
        """Run inference - parameters from 'parameters' property become kwargs"""
        result = self.model.transcribe(audio, language=language, task=task)
        return {"text": result["text"]}
```

The `parameters` property enables:
- `./playground params` shows your model's options automatically
- `./playground run <url> --language es --task translate` just works

### 3. Rebuild base image (one time)

```bash
cd base && ./build.sh
```

### 4. Deploy

```bash
./deploy.sh whisper-service whisper
```

## Deploying Existing Models

Once a model is in `models.yaml` and the base image is built:

```bash
# Instant deploy - just changes which model runs
./deploy.sh my-service depth-anything-3
./deploy.sh my-service whisper
./deploy.sh my-service segment-anything-2
```

**No rebuild needed** - all packages are in the base image.

## Commands

### Playground CLI (for running inference)

| Command | Description |
|---------|-------------|
| `./playground run <url>` | Run inference on an image |
| `./playground run <url> --param value` | Run with model parameters |
| `./playground params` | Show available parameters |
| `./playground status` | Check service health |
| `./playground stats` | View usage stats and cost info |
| `./playground outputs` | Open results folder |
| `./playground help` | Show all commands |

### Admin Commands (for deployment)

| Command | Description |
|---------|-------------|
| `./deploy.sh` | Deploy default model |
| `./deploy.sh <service> <model>` | Deploy specific model |
| `./deploy.sh --help` | Show help and list models |
| `./add-model.sh <name> <pip>` | Add a new model |
| `./logs.sh [service]` | View service logs |
| `cd base && ./build.sh` | Rebuild base image |

## Configuration

### Environment Variables

| Variable | Description | Required |
|----------|-------------|----------|
| `HF_TOKEN` | HuggingFace (a model hosting platform) token for gated models | For most models |
| `GPU_TYPE` | `nvidia-l4` (default) or `nvidia-h100-80gb` | No |
| `GCP_PROJECT_ID` | GCP project | For deployment |
| `GCP_REGION` | GCP region (default: us-central1) | No |
| `API_KEY` | API key for authentication (see below) | No |
| `ALLOWED_ORIGINS` | Comma-separated CORS origins (default: `*`) | No |
| `GCS_BUCKET` | GCS bucket for result storage | No |
| `GCS_ENABLED` | Enable GCS uploads (default: `true`) | No |

### Authentication (Optional)

API key authentication is **disabled by default** for ease of development. To enable it:

```bash
# Set API key when deploying
API_KEY=your-secret-key ./deploy.sh

# Or set in Cloud Run console
```

When enabled, clients must include the `X-API-Key` header:

```bash
# Without auth (default)
curl -X POST https://<your-service-url>/predict \
  -H "Content-Type: application/json" \
  -d '{"image_url": "https://picsum.photos/400/300"}'

# With auth enabled
curl -X POST https://<your-service-url>/predict \
  -H "Content-Type: application/json" \
  -H "X-API-Key: your-secret-key" \
  -d '{"image_url": "https://picsum.photos/400/300"}'
```

**Protected endpoints:** `/predict`, `/stitch`, `/splat`, `/generate-music`, `/ri3d/repair`, `/ri3d/inpaint`, `/mvcontrol/generate`, `/warmup`
**Unprotected endpoints:** `/health`, `/params`, `/docs`, `/stats`

### CORS Configuration

CORS is enabled by default with `allow_origins=*`. To restrict:

```bash
# Allow specific origins
ALLOWED_ORIGINS=https://myapp.com,https://staging.myapp.com ./deploy.sh
```

### GPU Options

```bash
# Default L4 - good balance (~$0.70/hr)
./deploy.sh

# H100 for large models or speed (~$7/hr)
GPU_TYPE=nvidia-h100-80gb ./deploy.sh
```

## Project Structure

```
Model_Playground/
├── playground           # Easy CLI for running inference
├── mcp_server.py        # MCP server for Claude Code CLI
├── models.yaml          # Model registry (pip packages, metadata)
├── models/
│   ├── __init__.py      # Auto-registration
│   ├── base.py          # Base class (override 'parameters' property)
│   ├── depth_anything_3.py
│   ├── depth_splat.py   # Gaussian Splat generation (fallback + DepthSplat)
│   ├── ri3d.py          # Repair-Inpaint 3D (smart stub for ESW pipeline)
│   └── mvcontrol.py     # Multi-view ControlNet generation (smart stub)
├── server.py            # FastAPI server (OpenAPI at /docs)
├── scripts/
│   ├── run_inference.py # Inference helper script
│   └── test_splat_pipeline.py  # Smoke test for the splat pipeline
├── examples/
│   ├── agent_sdk_example.py  # Claude Agent SDK integration example
│   └── image_to_splat.py    # Image URL → Gaussian Splat PLY (no server needed)
├── outputs/             # Local inference results (organized by model/date)
├── deploy.sh            # Main deploy script
├── add-model.sh         # Add new models
├── logs.sh              # View logs
├── base/
│   ├── Dockerfile       # Base image with all packages
│   └── build.sh         # Build base image
├── docs/
│   ├── agent-integration.md    # Guide for Claude Agent SDK/LangChain/etc.
│   ├── adding-models.md        # How to add new models
│   └── cold-start-optimization.md
├── Dockerfile           # Fast deploy (uses base)
└── Dockerfile.standalone # Slow deploy (no base needed)
```

## Agent Integration (Claude Agent SDK, LangChain, etc.)

Model Playground is designed to work well with AI agents:

### Claude Agent SDK (Recommended)

```bash
pip install claude-agent-sdk aiohttp

# Run the example
export ANTHROPIC_API_KEY=your-api-key
export MODEL_PLAYGROUND_URL=https://<your-service-url>
python examples/agent_sdk_example.py
```

See [examples/agent_sdk_example.py](examples/agent_sdk_example.py) for a complete working example.

### Claude Code CLI (MCP Server)

```bash
# Install MCP SDK
pip install -r requirements-mcp.txt

# Add to Claude Code's settings.json
{
  "mcpServers": {
    "model-playground": {
      "command": "python",
      "args": ["/path/to/mcp_server.py"]
    }
  }
}
```

Claude Code can then use tools like `run_depth_estimation`, `get_model_status`, etc.

### Direct API

- **OpenAPI docs**: Available at `/docs` on your deployed service
- **Structured errors**: All errors include `code`, `message`, `suggestion`
- **Model guide**: `GET /model/guide` returns use cases, parameter explanations, and limitations
- **Parameter discovery**: `GET /params` returns available options

See [docs/agent-integration.md](docs/agent-integration.md) for full integration guide.

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check + model readiness (includes splat model status) |
| `/models` | GET | List available models |
| `/params` | GET | Get parameters for current model |
| `/model/guide` | GET | Comprehensive model documentation for agents |
| `/stats` | GET | Usage statistics and cost info |
| `/warmup` | POST | Pre-load model |
| `/predict` | POST | Run depth estimation on an image |
| `/stitch` | POST | Stitch tile grid into a single depth map |
| `/splat` | POST | Generate Gaussian Splat PLY from tiles + depth maps |
| `/generate-music` | POST | Generate music from text prompt (ACE-Step 1.5) |
| `/ri3d/repair` | POST | Repair rendered image artifacts (RI3D) |
| `/ri3d/inpaint` | POST | Fill holes in rendered images (RI3D) |
| `/mvcontrol/generate` | POST | Multi-view consistent image generation (MVControl) |
| `/docs` | GET | OpenAPI Swagger UI |
| `/openapi.json` | GET | OpenAPI specification |

### Example Requests

```bash
# Basic inference
curl -X POST https://<your-service-url>/predict \
  -H "Content-Type: application/json" \
  -d '{"image_url": "https://picsum.photos/400/300"}'

# With parameters
curl -X POST https://<your-service-url>/predict \
  -H "Content-Type: application/json" \
  -d '{"image_url": "https://picsum.photos/400/300", "params": {"colormap": "plasma", "invert": true}}'

# Get available parameters
curl https://<your-service-url>/params
```

## Image → 3D Gaussian Splat

Generate a 3D Gaussian Splat (a point-cloud-based 3D representation optimized for real-time rendering) `.ply` from any image — no server required:

```bash
python examples/image_to_splat.py https://picsum.photos/512/512
python examples/image_to_splat.py photo.jpg -o scene.ply --angle 60
```

This runs locally using the depth-based fallback (no GPU needed). View the output by
dropping the `.ply` into [antimatter15.com/splat](https://antimatter15.com/splat/).

When the server is running, the full pipeline chains `/predict` → `/splat`:

```bash
# POST /splat with tiles + depth maps
curl -X POST https://<your-service-url>/splat \
  -H "Content-Type: application/json" \
  -d '{
    "tiles": [{"data": "<base64 RGB>", "depth": "<base64 depth>", "row": 0, "col": 0}],
    "camera_angle": 35
  }'
```

See [docs/MODEL_PLAYGROUND_SPLAT_ENDPOINT.md](docs/MODEL_PLAYGROUND_SPLAT_ENDPOINT.md) for the full specification.

## Costs

- **L4 GPU**: ~$0.70/hour while running
- **H100 GPU**: ~$7/hour while running
- **Scales to zero**: No cost when idle
- **Storage**: ~$0.02/GB/month for images

## Troubleshooting

**Model not loading?**
```bash
./logs.sh my-service
```

**Rate limited by HuggingFace?**
```bash
export HF_TOKEN=hf_your_token_here
./deploy.sh
```

**Need more GPU memory?**
```bash
GPU_TYPE=nvidia-h100-80gb ./deploy.sh
```

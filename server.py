import os
import httpx
import uuid
import base64
import time
import logging
import asyncio
from io import BytesIO
from datetime import datetime, timezone
from collections import deque
import functools
import threading

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # dotenv not required in container (env vars set by deploy)

import numpy as np
from fastapi import FastAPI, HTTPException, Request, Depends, Security
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import APIKeyHeader
from pydantic import BaseModel as PydanticModel, Field
from typing import Optional, List, Dict, Any
from PIL import Image
from enum import Enum

from models import get_model, MODELS, list_models


# =============================================================================
# Pydantic Models for OpenAPI Documentation
# =============================================================================

class ErrorCode(str, Enum):
    """Standard error codes for agent-friendly error handling."""
    MODEL_NOT_LOADED = "MODEL_NOT_LOADED"
    MODEL_LOADING = "MODEL_LOADING"
    INVALID_IMAGE_URL = "INVALID_IMAGE_URL"
    INVALID_IMAGE_FORMAT = "INVALID_IMAGE_FORMAT"
    INVALID_PARAMETERS = "INVALID_PARAMETERS"
    INVALID_AUDIO_PARAMS = "INVALID_AUDIO_PARAMS"
    INFERENCE_FAILED = "INFERENCE_FAILED"
    TIMEOUT = "TIMEOUT"
    GENERATION_TIMEOUT = "GENERATION_TIMEOUT"
    INTERNAL_ERROR = "INTERNAL_ERROR"


class ErrorResponse(PydanticModel):
    """Structured error response for agents."""
    error: bool = True
    code: ErrorCode = Field(description="Machine-readable error code")
    message: str = Field(description="Human-readable error message")
    details: Optional[Dict[str, Any]] = Field(default=None, description="Additional error context")
    suggestion: Optional[str] = Field(default=None, description="Suggested action to fix the error")


class ParameterInfo(PydanticModel):
    """Information about a model parameter."""
    name: str = Field(description="Parameter name (use in params dict)")
    type: str = Field(description="Parameter type: str, int, float, or bool")
    default: Any = Field(default=None, description="Default value if not specified")
    description: str = Field(default="", description="What this parameter does")
    choices: Optional[List[str]] = Field(default=None, description="Valid values for string parameters")


class ParametersResponse(PydanticModel):
    """Response from the /params endpoint."""
    model: str = Field(description="Name of the current model")
    parameters: List[ParameterInfo] = Field(description="List of available parameters")


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger(__name__)

# Configuration
MODEL_NAME = os.getenv("MODEL_NAME", "depth-anything-3")
GPU_TYPE = os.getenv("GPU_TYPE", "nvidia-l4")  # Set by deploy.sh
GCS_BUCKET = os.getenv("GCS_BUCKET", "model-playground-outputs")
GCS_ENABLED = os.getenv("GCS_ENABLED", "true").lower() == "true"

# Authentication (optional - if API_KEY is set, requests must include X-API-Key header)
API_KEY = os.getenv("API_KEY")  # If not set, auth is disabled
ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "*").split(",")

# API key header scheme
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def verify_api_key(api_key: str = Security(api_key_header)):
    """Verify API key if authentication is enabled."""
    if API_KEY is None:
        # Auth disabled - allow all requests
        return None
    if api_key is None or api_key != API_KEY:
        raise HTTPException(
            status_code=403,
            detail="Invalid or missing API key. Set X-API-Key header."
        )
    return api_key


# Cost rates (USD per hour)
GPU_COSTS = {
    "nvidia-l4": 0.70,
    "nvidia-h100-80gb": 7.00,
}

# Global model instance - loaded lazily
model = None
model_lock = threading.Lock()
model_loading = False
model_error = None

# Global splat model instance - loaded lazily
splat_model = None
splat_model_lock = threading.Lock()
splat_model_loading = False
splat_model_error = None

# Global ACE-Step model instance - loaded lazily
ace_step_model = None
ace_step_model_lock = threading.Lock()
ace_step_model_loading = False
ace_step_model_error = None

# Usage tracking (in-memory, resets on restart)
usage_stats = {
    "total_requests": 0,
    "successful_requests": 0,
    "failed_requests": 0,
    "total_inference_time_ms": 0,
    "started_at": datetime.now(timezone.utc).isoformat(),
}
recent_requests = deque(maxlen=100)  # Last 100 requests for debugging
stats_lock = threading.Lock()

# GCS client (lazy loaded)
_gcs_client = None


def get_gcs_client():
    """Get or create GCS client."""
    global _gcs_client
    if _gcs_client is None:
        try:
            from google.cloud import storage
            _gcs_client = storage.Client()
        except Exception as e:
            print(f"GCS client init failed: {e}")
            return None
    return _gcs_client


def upload_to_gcs(data: bytes, filename: str, content_type: str = "image/png") -> Optional[str]:
    """Upload data to GCS and return public URL."""
    client = get_gcs_client()
    if client is None:
        return None

    try:
        bucket = client.bucket(GCS_BUCKET)
        blob = bucket.blob(filename)
        blob.upload_from_string(data, content_type=content_type)
        blob.make_public()
        return blob.public_url
    except Exception as e:
        print(f"GCS upload failed: {e}")
        return None


def track_request(request_id: str, status: str, duration_ms: float, error: str = None):
    """Track request for usage stats."""
    with stats_lock:
        usage_stats["total_requests"] += 1
        if status == "success":
            usage_stats["successful_requests"] += 1
            usage_stats["total_inference_time_ms"] += duration_ms
        else:
            usage_stats["failed_requests"] += 1

        recent_requests.append({
            "request_id": request_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "status": status,
            "duration_ms": round(duration_ms, 2),
            "error": error,
        })


def get_loaded_model():
    """Get the model, loading it if necessary (lazy loading)"""
    global model, model_loading, model_error

    if model is not None:
        return model

    if model_error is not None:
        raise model_error

    with model_lock:
        if model is not None:
            return model

        if model_error is not None:
            raise model_error

        logger.info(f"Loading model: {MODEL_NAME}...")
        model_loading = True
        try:
            m = get_model(MODEL_NAME)
            m.load()
            logger.info(f"Model {m.name} ready!")
            globals()['model'] = m
            return m
        except Exception as e:
            model_error = e
            logger.error(f"Failed to load model: {e}")
            raise
        finally:
            model_loading = False


def get_loaded_splat_model():
    """Get the splat model, loading it if necessary (lazy loading).

    Unlike the depth model, errors are not cached permanently so that
    transient failures (network, OOM) can be retried on the next request.
    """
    global splat_model, splat_model_loading, splat_model_error

    if splat_model is not None:
        return splat_model

    with splat_model_lock:
        if splat_model is not None:
            return splat_model

        logger.info("Loading DepthSplat model...")
        splat_model_loading = True
        splat_model_error = None
        try:
            from models.depth_splat import DepthSplatWrapper
            m = DepthSplatWrapper()
            m.load()
            logger.info("DepthSplat model ready!")
            globals()['splat_model'] = m
            return m
        except Exception as e:
            splat_model_error = e
            logger.error(f"Failed to load DepthSplat model: {e}")
            raise
        finally:
            splat_model_loading = False


def get_loaded_ace_step_model():
    """Get the ACE-Step model, loading it if necessary (lazy loading).

    Unlike the depth model, errors are not cached permanently so that
    transient failures (network, OOM) can be retried on the next request.
    """
    global ace_step_model, ace_step_model_loading, ace_step_model_error

    if ace_step_model is not None:
        return ace_step_model

    with ace_step_model_lock:
        if ace_step_model is not None:
            return ace_step_model

        logger.info("Loading ACE-Step model...")
        ace_step_model_loading = True
        ace_step_model_error = None
        try:
            from models.ace_step import AceStepWrapper
            m = AceStepWrapper()
            m.load()
            logger.info("ACE-Step model ready!")
            globals()['ace_step_model'] = m
            return m
        except Exception as e:
            ace_step_model_error = e
            logger.error(f"Failed to load ACE-Step model: {e}")
            raise
        finally:
            ace_step_model_loading = False


app = FastAPI(
    title="Model Playground",
    description="""
## Quick prototyping server for open-source ML models on GPU

This API provides access to GPU-accelerated ML models for rapid experimentation.
Currently running: **depth-anything-3** (monocular depth estimation).

### For Agents (Claude, etc.)

This API is designed to be agent-friendly:
- **MCP Server available**: Use `mcp_server.py` for direct tool integration
- **Structured errors**: All errors include `code`, `message`, and `suggestion` fields
- **Parameter discovery**: Use `GET /params` to discover available model parameters
- **Status checking**: Use `GET /health` before inference to check readiness

### Quick Start

1. Check status: `GET /health`
2. See parameters: `GET /params`
3. Run inference: `POST /predict` with `{"image_url": "https://..."}`

### Cold Start Warning

The first request after deployment takes 30-60 seconds (model loading).
Subsequent requests are fast (~1 second). Use `POST /warmup` to pre-load.
    """,
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


class AgentFriendlyError(HTTPException):
    """Exception with structured error information for agents."""
    def __init__(
        self,
        status_code: int,
        code: ErrorCode,
        message: str,
        details: Dict[str, Any] = None,
        suggestion: str = None
    ):
        self.code = code
        self.message = message
        self.details = details
        self.suggestion = suggestion
        super().__init__(status_code=status_code, detail=message)


@app.exception_handler(AgentFriendlyError)
async def agent_error_handler(request: Request, exc: AgentFriendlyError):
    """Return structured errors for agents."""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": True,
            "code": exc.code.value,
            "message": exc.message,
            "details": exc.details,
            "suggestion": exc.suggestion,
        }
    )


class PredictRequest(PydanticModel):
    """Request to run model inference on an image."""
    image_url: str = Field(
        description="URL of the image to process. Must be publicly accessible (https://...).",
        examples=["https://picsum.photos/400/300"]
    )
    return_url: bool = Field(
        default=False,
        description="If true, upload result to GCS and return a shareable URL instead of base64 data."
    )
    params: Dict[str, Any] = Field(
        default={},
        description="Model-specific parameters. Use GET /params to see available options.",
        examples=[{"colormap": "plasma", "invert": True}]
    )


class PredictResult(PydanticModel):
    """Result from model inference."""
    depth_map: Optional[str] = Field(default=None, description="Base64-encoded PNG of the depth map")
    depth_map_url: Optional[str] = Field(default=None, description="Shareable URL (if return_url=true)")
    width: int = Field(description="Width of the processed image")
    height: int = Field(description="Height of the processed image")
    depth_min: float = Field(description="Minimum depth value in the image")
    depth_max: float = Field(description="Maximum depth value in the image")
    params_used: Dict[str, Any] = Field(description="Parameters that were applied")
    request_id: Optional[str] = Field(default=None, description="Unique ID for this request (for debugging)")


class PredictResponse(PydanticModel):
    """Response from model inference."""
    model: str = Field(description="Name of the model that processed the request")
    result: Dict[str, Any] = Field(description="Inference results including depth_map, dimensions, and params_used")


class TileInfo(PydanticModel):
    """Information about a single tile in a grid."""
    url: Optional[str] = Field(default=None, description="URL of the tile image (use this OR data, not both)")
    data: Optional[str] = Field(default=None, description="Base64-encoded PNG/JPG image data (use this OR url, not both)")
    row: int = Field(description="Row position in the grid (0-indexed, top to bottom)")
    col: int = Field(description="Column position in the grid (0-indexed, left to right)")


class StitchRequest(PydanticModel):
    """Request to process and stitch multiple tiles into a single depth map."""
    tiles: List[TileInfo] = Field(
        description="List of tiles with their grid positions. Each tile needs either 'url' or 'data' (base64). Tiles should form a complete grid.",
        examples=[[
            {"url": "https://example.com/tile_0_0.png", "row": 0, "col": 0},
            {"url": "https://example.com/tile_0_1.png", "row": 0, "col": 1},
            {"url": "https://example.com/tile_1_0.png", "row": 1, "col": 0},
            {"url": "https://example.com/tile_1_1.png", "row": 1, "col": 1},
        ]]
    )
    overlap: int = Field(
        default=64,
        description="Pixels of overlap between tiles for blending. Set to 0 for hard edges.",
        ge=0,
        le=256
    )
    normalize_global: bool = Field(
        default=True,
        description="If true, normalize depth values across all tiles for consistency. Recommended for terrain."
    )
    height_scale: float = Field(
        default=1.0,
        description="Contrast adjustment for depth. >1 exaggerates height differences (gamma correction). Use 1.5-2.0 for more dramatic terrain.",
        gt=0,
        le=5
    )
    invert: bool = Field(
        default=True,
        description="Invert depth so high=peaks, low=valleys. Recommended for terrain/heightmaps."
    )
    return_url: bool = Field(
        default=False,
        description="If true, upload results to GCS and return shareable URLs."
    )
    return_tiles: bool = Field(
        default=False,
        description="If true, also return individual tile depth maps (useful for debugging)."
    )


class StitchResponse(PydanticModel):
    """Response from tile stitching operation."""
    model: str = Field(description="Name of the model used")
    stitched_depth_map: Optional[str] = Field(default=None, description="Base64 PNG of stitched depth map")
    stitched_depth_map_url: Optional[str] = Field(default=None, description="URL if return_url=true")
    stitched_image: Optional[str] = Field(default=None, description="Base64 PNG of stitched original tiles")
    stitched_image_url: Optional[str] = Field(default=None, description="URL if return_url=true")
    width: int = Field(description="Width of stitched result")
    height: int = Field(description="Height of stitched result")
    grid_size: Dict[str, int] = Field(description="Grid dimensions (rows, cols)")
    tile_size: Dict[str, int] = Field(description="Individual tile dimensions")
    depth_range: Dict[str, float] = Field(description="Global depth min/max after normalization")
    tiles_processed: int = Field(description="Number of tiles successfully processed")
    request_id: str = Field(description="Unique ID for this request")


class SplatTileInfo(PydanticModel):
    """A tile with both RGB image and depth map for splat generation."""
    data: str = Field(description="Base64-encoded RGB image data (PNG/JPG)")
    depth: str = Field(description="Base64-encoded depth map data (grayscale PNG)")
    row: int = Field(description="Row position in the grid (0-indexed)")
    col: int = Field(description="Column position in the grid (0-indexed)")


class SplatRequest(PydanticModel):
    """Request to generate a Gaussian Splat PLY from tiles + depth maps."""
    tiles: List[SplatTileInfo] = Field(
        description="List of tiles with RGB data and depth maps, plus grid positions."
    )
    camera_angle: float = Field(
        default=35.0,
        description="Camera viewing angle in degrees from horizontal. 5=near-side view, 90=top-down.",
        ge=5,
        le=90,
    )
    output_format: str = Field(
        default="ply",
        description="Output format. Currently only 'ply' is supported.",
    )


class SplatResponse(PydanticModel):
    """Response from Gaussian Splat generation."""
    splat_ply: str = Field(description="Base64-encoded binary PLY file")
    point_count: int = Field(description="Number of Gaussian points in the splat")
    format: str = Field(description="Output format (ply)")
    generation_time_ms: float = Field(description="Time to generate the splat in milliseconds")


class GSplatViewData(PydanticModel):
    """A single collected view for gsplat training."""
    image_b64: str = Field(description="Base64-encoded JPEG/PNG image (inpainted full frame)")
    depth_b64: str = Field(description="Base64-encoded depth bytes — either raw float32 (H*W*4) or zlib-compressed float32")
    camtoworld: List[List[float]] = Field(description="4x4 camera-to-world matrix (row-major)")
    K: List[List[float]] = Field(description="3x3 intrinsic matrix (row-major)")
    width: int = Field(description="Image width in pixels")
    height: int = Field(description="Image height in pixels")


class GSplatTrainRequest(PydanticModel):
    """Request to train a 3DGS model from collected multi-view data."""
    views: Optional[List[GSplatViewData]] = Field(
        default=None,
        description="List of collected views with images, depths, and poses. "
        "Omit if using gcs_job_id to read views from GCS.",
    )
    gcs_job_id: Optional[str] = Field(
        default=None,
        description="Job ID whose views were pre-uploaded via /gsplat/upload-views. "
        "When set, views are read from GCS instead of the request body.",
    )
    num_iterations: int = Field(
        default=7000,
        description="Number of training iterations (more = better quality, slower).",
        ge=100,
        le=50000,
    )
    depth_lambda: float = Field(
        default=0.5,
        description="Weight for depth supervision loss.",
        ge=0.0,
        le=5.0,
    )
    output_format: str = Field(
        default="ply",
        description="Output format. Currently only 'ply' is supported.",
    )
    view_weights: Optional[List[float]] = Field(
        default=None,
        description="Optional per-view importance weights for weighted sampling. Same length as views.",
    )
    async_mode: bool = Field(
        default=False,
        description="If true, return a job_id immediately and run training asynchronously.",
    )
    resolution_schedule: Optional[List[List[float]]] = Field(
        default=None,
        description="Multi-resolution schedule as [[step_fraction, scale], ...]. "
        "E.g. [[0.0, 0.5], [0.5, 1.0]] starts at 50% res, switches to 100% at halfway.",
    )


class GSplatTrainResponse(PydanticModel):
    """Response from gsplat training."""
    ply_data: Optional[str] = Field(default=None, description="Base64-encoded binary PLY file (None if async or GCS)")
    ply_url: Optional[str] = Field(default=None, description="GCS URL of trained PLY (for large results)")
    point_count: int = Field(default=0, description="Number of gaussians in the trained model")
    format: str = Field(description="Output format (ply)")
    num_views: int = Field(description="Number of training views used")
    num_iterations: int = Field(description="Number of training iterations completed")
    training_time_ms: float = Field(description="Training time in milliseconds")
    job_id: Optional[str] = Field(default=None, description="Async job ID (only when async_mode=True)")


class GSplatJobStatus(PydanticModel):
    """Status of an async gsplat training job."""
    job_id: str = Field(description="Job identifier")
    status: str = Field(description="Job status: queued, running, completed, failed")
    progress: float = Field(default=0.0, description="Training progress 0.0 to 1.0")
    point_count: Optional[int] = Field(default=None, description="Number of gaussians (when completed)")
    ply_data: Optional[str] = Field(default=None, description="Base64-encoded PLY (when completed, if small enough)")
    ply_url: Optional[str] = Field(default=None, description="GCS URL of trained PLY (when completed, for large models)")
    training_time_ms: Optional[float] = Field(default=None, description="Training time in ms (when completed)")
    error: Optional[str] = Field(default=None, description="Error message (when failed)")


class GSplatUploadViewsRequest(PydanticModel):
    """Request to upload a chunk of views to GCS for later training."""
    job_id: str = Field(description="Job identifier (create one client-side, e.g. uuid4 hex)")
    views: List[GSplatViewData] = Field(description="Views in this chunk")
    chunk_index: int = Field(default=0, description="0-based chunk index")
    total_chunks: int = Field(default=1, description="Total number of chunks for this job")


class GSplatUploadViewsResponse(PydanticModel):
    """Response from view upload."""
    job_id: str = Field(description="Job identifier")
    chunk_index: int = Field(description="Chunk that was uploaded")
    views_in_chunk: int = Field(description="Number of views in this chunk")
    total_uploaded: int = Field(description="Total views uploaded so far for this job")
    gcs_prefix: str = Field(description="GCS prefix where views are stored")


class GSplatIterativeRequest(PydanticModel):
    """Request for multi-pass iterative gsplat training."""
    views: Optional[List[GSplatViewData]] = Field(
        default=None,
        description="Inline views (omit if using gcs_job_id).",
    )
    gcs_job_id: Optional[str] = Field(
        default=None,
        description="Job ID for pre-uploaded views in GCS.",
    )
    num_passes: int = Field(
        default=3,
        description="Number of training passes.",
        ge=1,
        le=10,
    )
    iterations_per_pass: int = Field(
        default=7000,
        description="Training iterations per pass.",
        ge=100,
        le=50000,
    )
    depth_lambda: float = Field(
        default=0.5,
        description="Depth supervision weight.",
        ge=0.0,
        le=5.0,
    )
    view_weights: Optional[List[float]] = Field(
        default=None,
        description="Optional per-view importance weights.",
    )
    save_checkpoints: bool = Field(
        default=True,
        description="Save intermediate PLY checkpoints to GCS after each pass.",
    )


class GSplatIterativeResponse(PydanticModel):
    """Response from iterative training."""
    job_id: str = Field(description="Async job ID for polling via /gsplat/jobs/{job_id}")
    status: str = Field(description="Initial status (queued)")
    num_passes: int = Field(description="Total passes planned")
    iterations_per_pass: int = Field(description="Iterations per pass")
    num_views: int = Field(description="Number of training views")


class DA3GSViewData(PydanticModel):
    """A single view for DA3 feed-forward 3DGS."""
    image_b64: str = Field(description="Base64-encoded JPEG/PNG image")
    camtoworld: List[List[float]] = Field(description="4x4 camera-to-world matrix (row-major)")
    K: List[List[float]] = Field(description="3x3 intrinsic matrix (row-major)")
    width: int = Field(description="Image width in pixels")
    height: int = Field(description="Image height in pixels")


class DA3GSRequest(PydanticModel):
    """Request for DA3 feed-forward 3DGS from multi-view images."""
    views: List[DA3GSViewData] = Field(
        description="List of views with images and camera parameters."
    )
    output_format: str = Field(
        default="ply",
        description="Output format. Currently only 'ply' is supported.",
    )
    max_gaussians: int = Field(
        default=200_000,
        description="Max gaussians to keep (top by opacity). 0 = no limit.",
    )


class DA3GSResponse(PydanticModel):
    """Response from DA3 feed-forward 3DGS."""
    ply_data: str = Field(description="Base64-encoded binary PLY file")
    point_count: int = Field(description="Number of gaussians in the output")
    format: str = Field(description="Output format (ply)")
    num_views: int = Field(description="Number of input views used")
    inference_time_ms: float = Field(description="Inference time in milliseconds")


class MusicGenerationRequest(PydanticModel):
    """Request to generate music from text prompt."""
    prompt: str = Field(
        description="Text description of the music to generate (max 512 chars)",
        examples=["calm piano music with soft strings", "upbeat electronic dance track"],
        max_length=512,
    )
    lyrics: str = Field(
        default="",
        description="Optional lyrics for vocal generation (max 4096 chars)",
        max_length=4096,
    )
    instrumental: bool = Field(
        default=False,
        description="If true, ignore lyrics and generate instrumental only",
    )
    duration_seconds: float = Field(
        default=30.0,
        description="Duration of generated audio in seconds",
        ge=10,
        le=600,
    )
    bpm: Optional[int] = Field(
        default=None,
        description="Tempo in beats per minute",
        ge=30,
        le=300,
    )
    key_scale: Optional[str] = Field(
        default=None,
        description="Musical key (e.g., 'C major', 'A minor', 'F# major')",
    )
    inference_steps: int = Field(
        default=8,
        description="Number of inference steps (8=fast, 50=quality)",
        ge=4,
        le=100,
    )
    guidance_scale: float = Field(
        default=7.0,
        description="How closely to follow the prompt (1-20)",
        ge=1.0,
        le=20.0,
    )
    seed: int = Field(
        default=-1,
        description="Random seed for reproducibility (-1 for random)",
    )
    output_format: str = Field(
        default="mp3",
        description="Audio output format",
        pattern="^(mp3|wav|flac)$",
    )
    return_url: bool = Field(
        default=False,
        description="If true, upload to GCS and return URL instead of base64",
    )


class MusicGenerationResponse(PydanticModel):
    """Response from music generation."""
    audio_data: Optional[str] = Field(
        default=None,
        description="Base64-encoded audio data (null if return_url=true)",
    )
    audio_url: Optional[str] = Field(
        default=None,
        description="GCS URL of uploaded audio (null if return_url=false)",
    )
    duration_seconds: float = Field(description="Actual duration of generated audio")
    sample_rate: int = Field(description="Audio sample rate in Hz")
    format: str = Field(description="Audio format (mp3, wav, flac)")
    seed_used: int = Field(description="Seed used for generation (for reproducibility)")
    generation_time_ms: float = Field(description="Time to generate audio in milliseconds")
    request_id: str = Field(description="Unique ID for this request")


@app.get("/health", tags=["Status"])
async def health():
    """
    Check service health and model readiness.

    Use this endpoint to verify the service is running and check if the model
    is loaded before making inference requests.

    **Model Status Values:**
    - `not_loaded`: Model will load on first request (30-60s cold start)
    - `loading`: Model is currently loading
    - `loaded`: Model is ready for inference
    - `error: ...`: Model failed to load

    **Tip for Agents:** Call this before `/predict` to check readiness.
    If `model_status` is `not_loaded`, consider calling `/warmup` first.
    """
    status = "healthy"
    model_status = "loaded" if model is not None else "not_loaded"
    if model_loading:
        model_status = "loading"
    if model_error:
        model_status = f"error: {model_error}"

    splat_status = "loaded" if splat_model is not None else "not_loaded"
    if splat_model_loading:
        splat_status = "loading"
    if splat_model_error:
        splat_status = f"error: {splat_model_error}"

    ace_step_status = "loaded" if ace_step_model is not None else "not_loaded"
    if ace_step_model_loading:
        ace_step_status = "loading"
    if ace_step_model_error:
        ace_step_status = f"error: {ace_step_model_error}"

    return {
        "status": status,
        "model_name": MODEL_NAME,
        "model_status": model_status,
        "splat_model_name": "depthsplat",
        "splat_model_status": splat_status,
        "ace_step_model_name": "ace-step",
        "ace_step_model_status": ace_step_status,
        "gpu_type": GPU_TYPE,
        "cost_per_hour": f"${GPU_COSTS.get(GPU_TYPE, 0.70):.2f}",
    }


@app.get("/models")
async def get_models():
    """List available models"""
    return {
        "available_models": list_models(),
        "current_model": MODEL_NAME,
    }


@app.get("/params", tags=["Discovery"], response_model=ParametersResponse)
async def get_params():
    """
    Get available parameters for the current model.

    Returns a list of parameters that can be passed in the `params` field
    of a `/predict` request. Each parameter includes:

    - **name**: Parameter name to use in the params dict
    - **type**: Data type (str, int, float, bool)
    - **default**: Default value if not specified
    - **choices**: Valid values (for string parameters with restricted options)
    - **description**: What the parameter does

    **Example Usage:**
    ```json
    POST /predict
    {
        "image_url": "https://example.com/photo.jpg",
        "params": {
            "colormap": "plasma",
            "invert": true,
            "max_size": 512
        }
    }
    ```

    **Tip for Agents:** Call this endpoint to discover what parameters
    are available before constructing a `/predict` request.
    """
    try:
        m = get_model(MODEL_NAME)
        return ParametersResponse(
            model=MODEL_NAME,
            parameters=[ParameterInfo(**p) for p in m.parameters],
        )
    except Exception as e:
        raise AgentFriendlyError(
            status_code=500,
            code=ErrorCode.INTERNAL_ERROR,
            message=f"Failed to get params: {str(e)}",
            suggestion="Check service logs or redeploy."
        )


@app.get("/model/guide", tags=["Discovery"])
async def get_model_guide():
    """
    Get comprehensive documentation for the current model.

    Returns detailed information to help agents understand:
    - **What the model does** and how it works
    - **Use cases** with example prompts
    - **Parameter guide** with technical details and practical effects
    - **Output interpretation** guide
    - **Known limitations**

    This endpoint provides everything an agent needs to:
    1. Decide if this model is appropriate for a task
    2. Choose the right parameters
    3. Interpret the results correctly

    **Tip for Agents:** Call this once to understand the model's capabilities
    before making decisions about parameters or interpreting results.
    """
    try:
        m = get_model(MODEL_NAME)
        return m.get_full_guide()
    except Exception as e:
        raise AgentFriendlyError(
            status_code=500,
            code=ErrorCode.INTERNAL_ERROR,
            message=f"Failed to get model guide: {str(e)}",
            suggestion="Check service logs or redeploy."
        )


@app.post("/warmup", tags=["Status"])
async def warmup(_api_key: str = Depends(verify_api_key)):
    """
    Pre-load the model to avoid cold start delays.

    Call this endpoint before making `/predict` requests to ensure the model
    is loaded and ready. Model loading takes 30-60 seconds.

    Returns immediately if the model is already loaded.

    **Tip for Agents:** Call this after checking `/health` shows
    `model_status: not_loaded` to trigger loading before inference.
    """
    try:
        m = get_loaded_model()
        return {"status": "ready", "model": m.name}
    except Exception as e:
        raise AgentFriendlyError(
            status_code=503,
            code=ErrorCode.MODEL_NOT_LOADED,
            message=f"Failed to load model: {str(e)}",
            suggestion="Check service logs or redeploy the service."
        )


@app.get("/stats")
async def get_stats():
    """Get usage statistics. Resets on service restart."""
    with stats_lock:
        stats = usage_stats.copy()
        avg_time = 0
        if stats["successful_requests"] > 0:
            avg_time = stats["total_inference_time_ms"] / stats["successful_requests"]

        # Calculate session duration and estimated cost
        started = datetime.fromisoformat(stats["started_at"])
        session_hours = (datetime.now(timezone.utc) - started).total_seconds() / 3600
        hourly_rate = GPU_COSTS.get(GPU_TYPE, 0.70)
        session_cost = session_hours * hourly_rate

        return {
            **stats,
            "avg_inference_time_ms": round(avg_time, 2),
            "recent_requests": list(recent_requests)[-10:],  # Last 10
            "gpu_type": GPU_TYPE,
            "cost_estimate": {
                "hourly_rate": f"${hourly_rate:.2f}",
                "session_hours": round(session_hours, 2),
                "session_cost": f"${session_cost:.2f}",
                "note": "Cost accrues only while container is running. Scales to zero when idle.",
            }
        }


@app.post("/predict", response_model=PredictResponse, tags=["Inference"])
async def predict(request: PredictRequest, _api_key: str = Depends(verify_api_key)):
    """
    Run model inference on an image.

    Processes the image at the given URL through the depth estimation model
    and returns a depth map showing the distance of each pixel from the camera.

    **Parameters:**
    - **image_url**: Public URL of an image (https://...)
    - **return_url**: Set to `true` to get a shareable URL instead of base64
    - **params**: Model-specific options (see `GET /params` for available options)

    **Response:**
    - **model**: Name of the model used
    - **result.depth_map**: Base64 PNG (or URL if return_url=true)
    - **result.width/height**: Dimensions of the processed image
    - **result.depth_min/depth_max**: Range of depth values
    - **result.params_used**: Parameters that were applied
    - **result.request_id**: Unique ID for debugging

    **Cold Start Warning:**
    First request after deployment takes 30-60 seconds (model loading).
    Check `GET /health` for model_status before calling.

    **Error Codes:**
    - `INVALID_IMAGE_URL`: Could not download the image
    - `INVALID_IMAGE_FORMAT`: Image could not be parsed
    - `INVALID_PARAMETERS`: Unknown parameter provided
    - `MODEL_NOT_LOADED`: Model failed to load
    - `INFERENCE_FAILED`: Model error during processing
    """
    request_id = str(uuid.uuid4())[:8]
    start_time = time.time()
    error_msg = None

    logger.info(f"[{request_id}] New request: {request.image_url[:80]}...")

    try:
        # Load model if not already loaded
        try:
            m = get_loaded_model()
        except Exception as e:
            error_msg = f"Model failed to load: {str(e)}"
            logger.error(f"[{request_id}] {error_msg}")
            raise AgentFriendlyError(
                status_code=503,
                code=ErrorCode.MODEL_NOT_LOADED,
                message=error_msg,
                suggestion="Check service logs with ./logs.sh or redeploy the service."
            )

        # Validate parameters against model's declared parameters
        if request.params and hasattr(m, 'parameters') and m.parameters:
            valid_params = {p['name'] for p in m.parameters}
            invalid = set(request.params.keys()) - valid_params
            if invalid:
                error_msg = f"Invalid parameters: {invalid}. Valid: {valid_params}"
                logger.warning(f"[{request_id}] {error_msg}")
                raise AgentFriendlyError(
                    status_code=400,
                    code=ErrorCode.INVALID_PARAMETERS,
                    message=error_msg,
                    details={"invalid": list(invalid), "valid": list(valid_params)},
                    suggestion="Use GET /params to see available parameters for this model."
                )

        # Download or decode image
        try:
            if request.image_url.startswith("data:"):
                # Handle data URIs: data:image/png;base64,iVBOR...
                try:
                    header, b64data = request.image_url.split(",", 1)
                    image_data = base64.b64decode(b64data)
                    logger.info(f"[{request_id}] Decoded data URI: {len(image_data)} bytes")
                except Exception as e:
                    raise AgentFriendlyError(
                        status_code=400,
                        code=ErrorCode.INVALID_IMAGE_URL,
                        message=f"Invalid data URI: {str(e)}",
                        suggestion="Use format: data:image/png;base64,<base64data>"
                    )
            else:
                headers = {"User-Agent": "ModelPlayground/1.0 (https://github.com)"}
                async with httpx.AsyncClient() as client:
                    response = await client.get(request.image_url, timeout=60.0, follow_redirects=True, headers=headers)
                    response.raise_for_status()
                    image_data = response.content
                logger.info(f"[{request_id}] Downloaded image: {len(image_data)} bytes")
        except httpx.TimeoutException:
            error_msg = "Image download timed out (60s limit)"
            logger.error(f"[{request_id}] {error_msg}")
            raise AgentFriendlyError(
                status_code=400,
                code=ErrorCode.TIMEOUT,
                message=error_msg,
                details={"url": request.image_url[:200]},
                suggestion="Try a different image URL or one from a faster server."
            )
        except httpx.HTTPStatusError as e:
            error_msg = f"Image URL returned {e.response.status_code}"
            logger.error(f"[{request_id}] {error_msg}")
            raise AgentFriendlyError(
                status_code=400,
                code=ErrorCode.INVALID_IMAGE_URL,
                message=error_msg,
                details={"status_code": e.response.status_code, "url": request.image_url[:200]},
                suggestion="Check that the URL is publicly accessible and returns a valid image."
            )
        except httpx.HTTPError as e:
            error_msg = f"Failed to download image: {type(e).__name__}"
            logger.error(f"[{request_id}] {error_msg}: {e}")
            raise AgentFriendlyError(
                status_code=400,
                code=ErrorCode.INVALID_IMAGE_URL,
                message=error_msg,
                details={"url": request.image_url[:200]},
                suggestion="Check that the URL is valid and publicly accessible."
            )

        # Load image
        try:
            image = Image.open(BytesIO(image_data)).convert("RGB")
            logger.info(f"[{request_id}] Image loaded: {image.size}")
        except Exception as e:
            error_msg = f"Invalid image format: {type(e).__name__}"
            logger.error(f"[{request_id}] {error_msg}: {e}")
            raise AgentFriendlyError(
                status_code=400,
                code=ErrorCode.INVALID_IMAGE_FORMAT,
                message=error_msg,
                suggestion="Use a valid image format: JPG, PNG, or WebP."
            )

        # Run inference
        inference_start = time.time()
        try:
            result = m.predict(image, **request.params)
            inference_time = (time.time() - inference_start) * 1000
            logger.info(f"[{request_id}] Inference complete: {inference_time:.0f}ms")
        except TypeError as e:
            # Usually means invalid parameter type
            error_msg = f"Parameter error: {str(e)}"
            logger.error(f"[{request_id}] {error_msg}")
            raise AgentFriendlyError(
                status_code=400,
                code=ErrorCode.INVALID_PARAMETERS,
                message=error_msg,
                suggestion="Check parameter types match what's expected (GET /params for details)."
            )
        except Exception as e:
            error_msg = f"Inference failed: {type(e).__name__}"
            logger.error(f"[{request_id}] {error_msg}: {e}")
            raise AgentFriendlyError(
                status_code=500,
                code=ErrorCode.INFERENCE_FAILED,
                message=f"{error_msg}: {str(e)}",
                suggestion="Try a different image or check service logs for details."
            )

        # Optionally upload to GCS and return URL
        # Skip GCS upload for metric mode (raw float32, not a valid image)
        is_metric = request.params.get("metric", False)
        if request.return_url and GCS_ENABLED and not is_metric:
            depth_map_bytes = base64.b64decode(result["depth_map"])

            # Generate filename: model/date/uuid.png
            date_str = datetime.now().strftime("%Y-%m-%d")
            file_id = str(uuid.uuid4())[:8]
            filename = f"{MODEL_NAME}/{date_str}/{file_id}.png"

            url = upload_to_gcs(depth_map_bytes, filename)
            if url:
                result["depth_map_url"] = url
                del result["depth_map"]  # Remove base64 to reduce response size
            else:
                # GCS failed, keep base64
                result["gcs_upload_failed"] = True

        # Track successful request
        duration_ms = (time.time() - start_time) * 1000
        track_request(request_id, "success", duration_ms)
        result["request_id"] = request_id

        return PredictResponse(model=m.name, result=result)

    except (HTTPException, AgentFriendlyError):
        # Track failed request
        duration_ms = (time.time() - start_time) * 1000
        track_request(request_id, "failed", duration_ms, error_msg)
        raise
    except Exception as e:
        # Unexpected error
        duration_ms = (time.time() - start_time) * 1000
        error_msg = f"Unexpected error: {type(e).__name__}"
        logger.error(f"[{request_id}] {error_msg}: {e}")
        track_request(request_id, "failed", duration_ms, error_msg)
        raise AgentFriendlyError(
            status_code=500,
            code=ErrorCode.INTERNAL_ERROR,
            message=error_msg,
            suggestion="Check service logs or try again."
        )


# =============================================================================
# Tile Stitching for World Maps
# =============================================================================

async def download_image(url: str, client: httpx.AsyncClient) -> Image.Image:
    """Download and parse an image from URL."""
    headers = {"User-Agent": "ModelPlayground/1.0 (https://github.com)"}
    response = await client.get(url, timeout=60.0, follow_redirects=True, headers=headers)
    response.raise_for_status()
    return Image.open(BytesIO(response.content)).convert("RGB")


def blend_overlap(left: np.ndarray, right: np.ndarray, overlap: int, axis: int) -> np.ndarray:
    """Blend two arrays in their overlap region along the specified axis.

    Works with both grayscale (2D) and RGB (3D) arrays.
    """
    if overlap <= 0:
        return np.concatenate([left, right], axis=axis)

    # Create linear blend weights
    weights = np.linspace(0, 1, overlap, dtype=np.float32)

    if axis == 1:  # Horizontal blend (left-right)
        # Left array: everything except the overlap on the right
        left_main = left[:, :-overlap]
        left_overlap = left[:, -overlap:].astype(np.float32)

        # Right array: everything except the overlap on the left
        right_overlap = right[:, :overlap].astype(np.float32)
        right_main = right[:, overlap:]

        # Reshape weights for broadcasting: (overlap,) -> (1, overlap) or (1, overlap, 1)
        if left.ndim == 3:  # RGB: (H, W, C)
            weights_h = weights.reshape(1, -1, 1)
        else:  # Grayscale: (H, W)
            weights_h = weights.reshape(1, -1)

        # Blend the overlap region
        blended = left_overlap * (1 - weights_h) + right_overlap * weights_h

        return np.concatenate([left_main, blended.astype(left.dtype), right_main], axis=1)

    else:  # Vertical blend (top-bottom), axis == 0
        # Top array: everything except the overlap on the bottom
        top_main = left[:-overlap, :]
        top_overlap = left[-overlap:, :].astype(np.float32)

        # Bottom array: everything except the overlap on the top
        bottom_overlap = right[:overlap, :].astype(np.float32)
        bottom_main = right[overlap:, :]

        # Reshape weights for broadcasting: (overlap,) -> (overlap, 1) or (overlap, 1, 1)
        if left.ndim == 3:  # RGB: (H, W, C)
            weights_v = weights.reshape(-1, 1, 1)
        else:  # Grayscale: (H, W)
            weights_v = weights.reshape(-1, 1)

        # Blend the overlap region
        blended = top_overlap * (1 - weights_v) + bottom_overlap * weights_v

        return np.concatenate([top_main, blended.astype(left.dtype), bottom_main], axis=0)


def stitch_grid(tiles: Dict[tuple, np.ndarray], rows: int, cols: int, overlap: int) -> np.ndarray:
    """Stitch a grid of tiles into a single array with overlap blending."""
    # First, stitch rows horizontally
    row_strips = []
    for r in range(rows):
        row_tiles = [tiles[(r, c)] for c in range(cols)]

        # Blend horizontally across the row
        strip = row_tiles[0]
        for c in range(1, cols):
            strip = blend_overlap(strip, row_tiles[c], overlap, axis=1)

        row_strips.append(strip)

    # Then, stitch rows vertically
    result = row_strips[0]
    for r in range(1, rows):
        result = blend_overlap(result, row_strips[r], overlap, axis=0)

    return result


@app.post("/stitch", response_model=StitchResponse, tags=["Terrain"])
async def stitch_tiles(request: StitchRequest, _api_key: str = Depends(verify_api_key)):
    """
    Process multiple tiles and stitch them into a single depth map.

    This endpoint is designed for creating depth maps from tiled world maps.
    It processes each tile through depth estimation, then stitches them together
    with optional overlap blending for seamless results.

    **Use Case:** Converting a tiled 2D world map into a 3D terrain heightmap.

    **Workflow:**
    1. Provide tiles with their grid positions (row, col)
    2. Each tile is processed through depth estimation
    3. Tiles are stitched with overlap blending
    4. Optionally normalize depth globally for consistency
    5. Returns both the stitched depth map and original image

    **Parameters:**
    - **tiles**: List of tile URLs with grid positions
    - **overlap**: Pixels to blend between tiles (0 for hard edges)
    - **normalize_global**: Normalize depth across all tiles (recommended)
    - **height_scale**: Exaggerate height differences (>1)
    - **invert**: Make high values = peaks (recommended for terrain)
    - **return_tiles**: Also return individual tile depths (debugging)

    **Response:**
    - **stitched_depth_map**: Combined depth map (base64 or URL)
    - **stitched_image**: Combined original tiles (base64 or URL)
    - **depth_range**: Global min/max for interpreting values

    **Tip:** For terrain heightmaps, use `invert=true` and `normalize_global=true`.
    """
    request_id = str(uuid.uuid4())[:8]
    start_time = time.time()

    logger.info(f"[{request_id}] Stitch request: {len(request.tiles)} tiles")

    # Limits to prevent resource exhaustion
    MAX_TILES = 25  # 5x5 grid max
    MAX_GRID_DIM = 5

    try:
        # Validate grid
        if not request.tiles:
            raise AgentFriendlyError(
                status_code=400,
                code=ErrorCode.INVALID_PARAMETERS,
                message="No tiles provided",
                suggestion="Provide at least one tile with url, row, and col."
            )

        # Check tile count limit
        if len(request.tiles) > MAX_TILES:
            raise AgentFriendlyError(
                status_code=400,
                code=ErrorCode.INVALID_PARAMETERS,
                message=f"Too many tiles: {len(request.tiles)} exceeds maximum of {MAX_TILES}",
                suggestion=f"Reduce grid size to at most {MAX_GRID_DIM}x{MAX_GRID_DIM}."
            )

        # Validate row/col values are non-negative
        for tile in request.tiles:
            if tile.row < 0 or tile.col < 0:
                raise AgentFriendlyError(
                    status_code=400,
                    code=ErrorCode.INVALID_PARAMETERS,
                    message=f"Invalid tile position: row={tile.row}, col={tile.col}. Positions must be non-negative.",
                    suggestion="Use 0-indexed positions starting from (0, 0)."
                )

        # Determine grid dimensions
        max_row = max(t.row for t in request.tiles)
        max_col = max(t.col for t in request.tiles)
        num_rows = max_row + 1
        num_cols = max_col + 1

        # Check grid dimension limits
        if num_rows > MAX_GRID_DIM or num_cols > MAX_GRID_DIM:
            raise AgentFriendlyError(
                status_code=400,
                code=ErrorCode.INVALID_PARAMETERS,
                message=f"Grid too large: {num_rows}x{num_cols} exceeds maximum of {MAX_GRID_DIM}x{MAX_GRID_DIM}",
                suggestion=f"Reduce grid dimensions to at most {MAX_GRID_DIM}x{MAX_GRID_DIM}."
            )

        # Check for duplicate positions and gaps
        positions = {(t.row, t.col) for t in request.tiles}
        if len(positions) != len(request.tiles):
            raise AgentFriendlyError(
                status_code=400,
                code=ErrorCode.INVALID_PARAMETERS,
                message="Duplicate tile positions found",
                suggestion="Each (row, col) position should have exactly one tile."
            )

        expected_positions = {(r, c) for r in range(num_rows) for c in range(num_cols)}
        missing_positions = expected_positions - positions
        if missing_positions:
            missing_list = sorted(missing_positions)[:5]  # Show first 5
            raise AgentFriendlyError(
                status_code=400,
                code=ErrorCode.INVALID_PARAMETERS,
                message=f"Incomplete grid: missing tiles at positions {missing_list}{'...' if len(missing_positions) > 5 else ''}",
                details={"missing_count": len(missing_positions), "grid": f"{num_rows}x{num_cols}"},
                suggestion="Ensure all grid positions from (0,0) to (max_row, max_col) are filled."
            )

        # Load model
        try:
            m = get_loaded_model()
        except Exception as e:
            raise AgentFriendlyError(
                status_code=503,
                code=ErrorCode.MODEL_NOT_LOADED,
                message=f"Model failed to load: {str(e)}",
                suggestion="Check service logs or redeploy."
            )

        # Validate that each tile has either url or data
        for tile in request.tiles:
            if not tile.url and not tile.data:
                raise AgentFriendlyError(
                    status_code=400,
                    code=ErrorCode.INVALID_PARAMETERS,
                    message=f"Tile at ({tile.row}, {tile.col}) has neither 'url' nor 'data'",
                    suggestion="Provide either a 'url' or base64 'data' for each tile."
                )
            if tile.url and tile.data:
                raise AgentFriendlyError(
                    status_code=400,
                    code=ErrorCode.INVALID_PARAMETERS,
                    message=f"Tile at ({tile.row}, {tile.col}) has both 'url' and 'data'",
                    suggestion="Provide either 'url' OR 'data', not both."
                )

        # Load tiles (from URL or base64 data)
        logger.info(f"[{request_id}] Loading {len(request.tiles)} tiles...")
        tile_images = {}

        # Separate URL tiles (need async download) from base64 tiles (decode directly)
        url_tiles = [(tile.row, tile.col, tile.url) for tile in request.tiles if tile.url]
        data_tiles = [(tile.row, tile.col, tile.data) for tile in request.tiles if tile.data]

        # Decode base64 tiles
        for row, col, b64_data in data_tiles:
            try:
                img_bytes = base64.b64decode(b64_data)
                img = Image.open(BytesIO(img_bytes)).convert("RGB")
                tile_images[(row, col)] = img
            except Exception as e:
                raise AgentFriendlyError(
                    status_code=400,
                    code=ErrorCode.INVALID_IMAGE_FORMAT,
                    message=f"Failed to decode base64 tile at ({row}, {col}): {str(e)}",
                    suggestion="Ensure tile data is valid base64-encoded PNG or JPG."
                )

        # Download URL tiles concurrently
        if url_tiles:
            async with httpx.AsyncClient() as client:
                download_tasks = {}
                for row, col, url in url_tiles:
                    download_tasks[(row, col)] = download_image(url, client)

                results = await asyncio.gather(*download_tasks.values(), return_exceptions=True)

                for (pos, _), result in zip(download_tasks.items(), results):
                    if isinstance(result, Exception):
                        raise AgentFriendlyError(
                            status_code=400,
                            code=ErrorCode.INVALID_IMAGE_URL,
                            message=f"Failed to download tile at ({pos[0]}, {pos[1]}): {str(result)}",
                            suggestion="Check that all tile URLs are accessible."
                        )
                    tile_images[pos] = result

        # Verify all tiles are the same size
        tile_sizes = {pos: img.size for pos, img in tile_images.items()}
        unique_sizes = set(tile_sizes.values())
        if len(unique_sizes) > 1:
            raise AgentFriendlyError(
                status_code=400,
                code=ErrorCode.INVALID_PARAMETERS,
                message=f"Tiles have different sizes: {unique_sizes}",
                details={"tile_sizes": {f"({k[0]},{k[1]})": v for k, v in tile_sizes.items()}},
                suggestion="All tiles must have the same dimensions."
            )

        tile_width, tile_height = list(unique_sizes)[0]
        logger.info(f"[{request_id}] All tiles are {tile_width}x{tile_height}")

        # Validate overlap is smaller than tile dimensions
        if request.overlap >= tile_width or request.overlap >= tile_height:
            raise AgentFriendlyError(
                status_code=400,
                code=ErrorCode.INVALID_PARAMETERS,
                message=f"Overlap ({request.overlap}px) must be smaller than tile dimensions ({tile_width}x{tile_height})",
                details={"overlap": request.overlap, "tile_size": f"{tile_width}x{tile_height}"},
                suggestion=f"Use overlap less than {min(tile_width, tile_height)}. Recommended: 10-20% of tile size."
            )

        # Process each tile through depth estimation
        logger.info(f"[{request_id}] Processing tiles through depth model...")
        tile_depths = {}
        depth_min_global = float('inf')
        depth_max_global = float('-inf')

        for pos, img in tile_images.items():
            result = m.predict(img, colormap="gray", invert=False, raw=False)

            # Decode depth map to numpy array
            depth_bytes = base64.b64decode(result["depth_map"])
            depth_img = Image.open(BytesIO(depth_bytes)).convert("L")
            depth_array = np.array(depth_img, dtype=np.float32) / 255.0

            tile_depths[pos] = depth_array
            depth_min_global = min(depth_min_global, result["depth_min"])
            depth_max_global = max(depth_max_global, result["depth_max"])

            logger.info(f"[{request_id}] Processed tile ({pos[0]}, {pos[1]})")

        # Stitch original images
        logger.info(f"[{request_id}] Stitching original images...")
        tile_arrays = {pos: np.array(img) for pos, img in tile_images.items()}
        stitched_image_array = stitch_grid(tile_arrays, num_rows, num_cols, request.overlap)

        # Stitch depth maps
        logger.info(f"[{request_id}] Stitching depth maps...")
        stitched_depth_array = stitch_grid(tile_depths, num_rows, num_cols, request.overlap)

        # Normalize globally if requested
        if request.normalize_global:
            d_min = stitched_depth_array.min()
            d_max = stitched_depth_array.max()
            if d_max > d_min:
                stitched_depth_array = (stitched_depth_array - d_min) / (d_max - d_min)
            depth_min_global = 0.0
            depth_max_global = 1.0

        # Apply height scale as gamma correction (preserves 0-1 range while adjusting contrast)
        # height_scale > 1: exaggerates differences (gamma < 1)
        # height_scale < 1: compresses differences (gamma > 1)
        if request.height_scale != 1.0:
            gamma = 1.0 / request.height_scale
            stitched_depth_array = np.power(stitched_depth_array, gamma)

        # Invert if requested (so peaks = high values)
        if request.invert:
            stitched_depth_array = 1.0 - stitched_depth_array

        # Convert back to images
        stitched_image = Image.fromarray(stitched_image_array.astype(np.uint8))
        stitched_depth = Image.fromarray((stitched_depth_array * 255).astype(np.uint8))

        # Encode results
        def encode_image(img: Image.Image) -> str:
            buffer = BytesIO()
            img.save(buffer, format="PNG")
            return base64.b64encode(buffer.getvalue()).decode("utf-8")

        stitched_image_b64 = encode_image(stitched_image)
        stitched_depth_b64 = encode_image(stitched_depth)

        # Optionally upload to GCS
        stitched_image_url = None
        stitched_depth_url = None

        if request.return_url and GCS_ENABLED:
            date_str = datetime.now().strftime("%Y-%m-%d")

            # Upload stitched image
            img_filename = f"stitch/{date_str}/{request_id}_image.png"
            stitched_image_url = upload_to_gcs(base64.b64decode(stitched_image_b64), img_filename)

            # Upload stitched depth
            depth_filename = f"stitch/{date_str}/{request_id}_depth.png"
            stitched_depth_url = upload_to_gcs(base64.b64decode(stitched_depth_b64), depth_filename)

        duration_ms = (time.time() - start_time) * 1000
        track_request(request_id, "success", duration_ms)

        logger.info(f"[{request_id}] Stitch complete: {stitched_depth.width}x{stitched_depth.height} in {duration_ms:.0f}ms")

        return StitchResponse(
            model=m.name,
            stitched_depth_map=stitched_depth_b64 if not stitched_depth_url else None,
            stitched_depth_map_url=stitched_depth_url,
            stitched_image=stitched_image_b64 if not stitched_image_url else None,
            stitched_image_url=stitched_image_url,
            width=stitched_depth.width,
            height=stitched_depth.height,
            grid_size={"rows": num_rows, "cols": num_cols},
            tile_size={"width": tile_width, "height": tile_height},
            depth_range={"min": depth_min_global, "max": depth_max_global},
            tiles_processed=len(request.tiles),
            request_id=request_id,
        )

    except (HTTPException, AgentFriendlyError):
        duration_ms = (time.time() - start_time) * 1000
        track_request(request_id, "failed", duration_ms)
        raise
    except Exception as e:
        duration_ms = (time.time() - start_time) * 1000
        error_msg = f"Stitch failed: {type(e).__name__}: {str(e)}"
        logger.error(f"[{request_id}] {error_msg}")
        track_request(request_id, "failed", duration_ms, error_msg)
        raise AgentFriendlyError(
            status_code=500,
            code=ErrorCode.INTERNAL_ERROR,
            message=error_msg,
            suggestion="Check service logs for details."
        )


# =============================================================================
# Gaussian Splat Generation
# =============================================================================

@app.post("/splat", response_model=SplatResponse, tags=["Terrain"])
async def generate_splat(request: SplatRequest, _api_key: str = Depends(verify_api_key)):
    """
    Generate a Gaussian Splat PLY file from tile images and depth maps.

    Takes a grid of tiles (each with an RGB image and a depth map) and produces
    a binary PLY file containing Gaussian splat data suitable for 3D rendering.

    **Workflow:**
    1. Provide tiles with base64 RGB images and depth maps, plus grid positions
    2. Tiles are stitched into a single image + depth map
    3. Camera poses are generated from grid dimensions and camera angle
    4. Gaussian splat parameters are computed (positions, colors, scales, rotations)
    5. Returns a base64-encoded binary PLY file

    **Parameters:**
    - **tiles**: List of tiles with `data` (base64 RGB), `depth` (base64 depth), `row`, `col`
    - **camera_angle**: Viewing angle in degrees (0=side, 90=top-down, default 35)
    - **output_format**: Output format, currently only "ply"

    **Response:**
    - **splat_ply**: Base64-encoded binary PLY file
    - **point_count**: Number of Gaussian points
    - **generation_time_ms**: Processing time
    """
    request_id = str(uuid.uuid4())[:8]
    start_time = time.time()

    logger.info(f"[{request_id}] Splat request: {len(request.tiles)} tiles")

    MAX_TILES = 25

    try:
        # Validate tiles
        if not request.tiles:
            raise AgentFriendlyError(
                status_code=400,
                code=ErrorCode.INVALID_PARAMETERS,
                message="No tiles provided",
                suggestion="Provide at least one tile with data, depth, row, and col.",
            )

        if len(request.tiles) > MAX_TILES:
            raise AgentFriendlyError(
                status_code=400,
                code=ErrorCode.INVALID_PARAMETERS,
                message=f"Too many tiles: {len(request.tiles)} exceeds maximum of {MAX_TILES}",
                suggestion="Reduce grid size to at most 5x5.",
            )

        if request.output_format != "ply":
            raise AgentFriendlyError(
                status_code=400,
                code=ErrorCode.INVALID_PARAMETERS,
                message=f"Unsupported output format: {request.output_format}",
                suggestion="Use output_format='ply'.",
            )

        # Validate grid completeness
        positions = {(t.row, t.col) for t in request.tiles}
        if len(positions) != len(request.tiles):
            raise AgentFriendlyError(
                status_code=400,
                code=ErrorCode.INVALID_PARAMETERS,
                message="Duplicate tile positions found",
                suggestion="Each (row, col) position should have exactly one tile.",
            )

        for tile in request.tiles:
            if tile.row < 0 or tile.col < 0:
                raise AgentFriendlyError(
                    status_code=400,
                    code=ErrorCode.INVALID_PARAMETERS,
                    message=f"Invalid tile position: row={tile.row}, col={tile.col}",
                    suggestion="Use 0-indexed non-negative positions.",
                )

        max_row = max(t.row for t in request.tiles)
        max_col = max(t.col for t in request.tiles)
        num_rows = max_row + 1
        num_cols = max_col + 1

        expected = {(r, c) for r in range(num_rows) for c in range(num_cols)}
        missing = expected - positions
        if missing:
            raise AgentFriendlyError(
                status_code=400,
                code=ErrorCode.INVALID_PARAMETERS,
                message=f"Incomplete grid: missing tiles at {sorted(missing)[:5]}",
                suggestion="Ensure all grid positions are filled.",
            )

        # Decode tiles
        tile_images = {}
        tile_depths = {}

        for tile in request.tiles:
            pos = (tile.row, tile.col)
            try:
                img_bytes = base64.b64decode(tile.data)
                img = Image.open(BytesIO(img_bytes)).convert("RGB")
                tile_images[pos] = img
            except Exception as e:
                raise AgentFriendlyError(
                    status_code=400,
                    code=ErrorCode.INVALID_IMAGE_FORMAT,
                    message=f"Failed to decode RGB tile at {pos}: {e}",
                    suggestion="Ensure tile data is valid base64-encoded PNG or JPG.",
                )

            try:
                depth_bytes = base64.b64decode(tile.depth)
                depth_img = Image.open(BytesIO(depth_bytes)).convert("L")
                tile_depths[pos] = depth_img
            except Exception as e:
                raise AgentFriendlyError(
                    status_code=400,
                    code=ErrorCode.INVALID_IMAGE_FORMAT,
                    message=f"Failed to decode depth tile at {pos}: {e}",
                    suggestion="Ensure depth data is valid base64-encoded grayscale PNG.",
                )

        # Verify all tiles same size
        sizes = {pos: img.size for pos, img in tile_images.items()}
        unique_sizes = set(sizes.values())
        if len(unique_sizes) > 1:
            raise AgentFriendlyError(
                status_code=400,
                code=ErrorCode.INVALID_PARAMETERS,
                message=f"Tiles have different sizes: {unique_sizes}",
                suggestion="All tiles must have the same dimensions.",
            )

        tile_w, tile_h = list(unique_sizes)[0]

        # Verify depth tiles match RGB tile dimensions
        for pos, depth_img in tile_depths.items():
            if depth_img.size != (tile_w, tile_h):
                raise AgentFriendlyError(
                    status_code=400,
                    code=ErrorCode.INVALID_PARAMETERS,
                    message=f"Depth tile at {pos} size {depth_img.size} doesn't match RGB tile size ({tile_w}, {tile_h})",
                    suggestion="Depth maps must have the same dimensions as their RGB tiles.",
                )

        # Stitch into single image + depth map
        img_arrays = {pos: np.array(img) for pos, img in tile_images.items()}
        depth_arrays = {pos: np.array(img, dtype=np.float32) / 255.0
                        for pos, img in tile_depths.items()}

        stitched_image = stitch_grid(img_arrays, num_rows, num_cols, overlap=0)
        stitched_depth = stitch_grid(depth_arrays, num_rows, num_cols, overlap=0)

        logger.info(f"[{request_id}] Stitched: {stitched_image.shape}, depth: {stitched_depth.shape}")

        # Generate camera poses
        from models.depth_splat import generate_camera_poses, export_ply

        intrinsics, extrinsics = generate_camera_poses(
            grid_rows=num_rows,
            grid_cols=num_cols,
            tile_size=tile_w,
            camera_angle_deg=request.camera_angle,
            tile_height=tile_h,
        )

        # Load splat model and generate
        try:
            sm = get_loaded_splat_model()
        except Exception as e:
            raise AgentFriendlyError(
                status_code=503,
                code=ErrorCode.MODEL_NOT_LOADED,
                message=f"Splat model failed to load: {e}",
                suggestion="Check service logs or redeploy.",
            )

        # Run generation with timeout
        loop = asyncio.get_running_loop()
        generate_fn = functools.partial(
            sm.generate_splat, stitched_image, stitched_depth, intrinsics, extrinsics
        )

        try:
            gaussians = await asyncio.wait_for(
                loop.run_in_executor(None, generate_fn),
                timeout=120.0,
            )
        except asyncio.TimeoutError:
            raise AgentFriendlyError(
                status_code=504,
                code=ErrorCode.TIMEOUT,
                message="Splat generation timed out (120s limit)",
                suggestion="Try with fewer or smaller tiles.",
            )
        except Exception as e:
            raise AgentFriendlyError(
                status_code=500,
                code=ErrorCode.INFERENCE_FAILED,
                message=f"Splat generation failed: {e}",
                suggestion="Check service logs for details.",
            )

        # Export to PLY
        ply_bytes = export_ply(
            means=gaussians["means"],
            colors=gaussians["colors"],
            opacities=gaussians["opacities"],
            scales=gaussians["scales"],
            rotations=gaussians["rotations"],
        )

        ply_b64 = base64.b64encode(ply_bytes).decode("utf-8")
        point_count = gaussians["means"].shape[0]

        duration_ms = (time.time() - start_time) * 1000
        track_request(request_id, "success", duration_ms)

        logger.info(f"[{request_id}] Splat complete: {point_count} points, {len(ply_bytes)} bytes in {duration_ms:.0f}ms")

        return SplatResponse(
            splat_ply=ply_b64,
            point_count=point_count,
            format="ply",
            generation_time_ms=round(duration_ms, 2),
        )

    except (HTTPException, AgentFriendlyError):
        duration_ms = (time.time() - start_time) * 1000
        track_request(request_id, "failed", duration_ms)
        raise
    except Exception as e:
        duration_ms = (time.time() - start_time) * 1000
        error_msg = f"Splat failed: {type(e).__name__}: {e}"
        logger.error(f"[{request_id}] {error_msg}")
        track_request(request_id, "failed", duration_ms, error_msg)
        raise AgentFriendlyError(
            status_code=500,
            code=ErrorCode.INTERNAL_ERROR,
            message=error_msg,
            suggestion="Check service logs for details.",
        )


# =============================================================================
# gsplat 3DGS Training
# =============================================================================

@app.post("/gsplat/train", response_model=GSplatTrainResponse, tags=["Terrain"])
async def gsplat_train(request: GSplatTrainRequest, _api_key: str = Depends(verify_api_key)):
    """
    Train a 3D Gaussian Splatting model from collected multi-view data.

    Takes a set of (image, depth, pose) tuples collected by the Martini orbit
    collector and runs gsplat optimization with depth supervision to produce
    a clean, trained .ply file.

    **Workflow:**
    1. Collect views using Martini's orbit_collector (images, depths, poses)
    2. POST all views to this endpoint
    3. gsplat initializes gaussians from depth backprojection
    4. Runs differentiable rendering optimization (RGB + depth loss)
    5. Returns a trained .ply file

    **Parameters:**
    - **views**: List of views, each with image, depth, camera pose, and intrinsics
    - **num_iterations**: Training iterations (default 7000, more = better quality)
    - **depth_lambda**: Weight for depth supervision (default 0.5)

    **Response:**
    - **ply_data**: Base64-encoded binary PLY file
    - **point_count**: Number of gaussians
    - **training_time_ms**: Training duration

    **Cold Start Warning:**
    First request loads gsplat (fast, <5s). Training takes 30-90s on L4 GPU.
    """
    request_id = str(uuid.uuid4())[:8]
    start_time = time.time()

    n_views_label = len(request.views) if request.views else f"gcs:{request.gcs_job_id}"
    logger.info(f"[{request_id}] gsplat train request: {n_views_label} views, {request.num_iterations} iterations")

    try:
        # Validate: must have either inline views or gcs_job_id
        if not request.views and not request.gcs_job_id:
            raise AgentFriendlyError(
                status_code=400,
                code=ErrorCode.INVALID_PARAMETERS,
                message="No views provided. Supply either 'views' (inline) or 'gcs_job_id' (pre-uploaded).",
                suggestion="Upload views via /gsplat/upload-views first, then pass gcs_job_id here.",
            )

        if request.output_format != "ply":
            raise AgentFriendlyError(
                status_code=400,
                code=ErrorCode.INVALID_PARAMETERS,
                message=f"Unsupported output format: {request.output_format}",
                suggestion="Use output_format='ply'.",
            )

        # Load views from GCS or decode inline
        if request.gcs_job_id:
            logger.info(f"[{request_id}] Loading views from GCS for job {request.gcs_job_id}")
            try:
                images_np, depths_np, c2ws_np, Ks_np = _download_views_from_gcs(request.gcs_job_id)
            except Exception as e:
                raise AgentFriendlyError(
                    status_code=400,
                    code=ErrorCode.INVALID_PARAMETERS,
                    message=f"Failed to load views from GCS: {e}",
                    suggestion="Ensure views were uploaded via /gsplat/upload-views with this job_id.",
                )
        else:
            # Decode inline views
            if len(request.views) < 2:
                raise AgentFriendlyError(
                    status_code=400,
                    code=ErrorCode.INVALID_PARAMETERS,
                    message=f"Need at least 2 views, got {len(request.views)}",
                    suggestion="Collect more views from the orbit collector.",
                )

            images_np = []
            depths_np = []
            c2ws_np = []
            Ks_np = []

            for i, view in enumerate(request.views):
                try:
                    img_bytes = base64.b64decode(view.image_b64)
                    img = Image.open(BytesIO(img_bytes)).convert("RGB")
                    images_np.append(np.array(img))
                except Exception as e:
                    raise AgentFriendlyError(
                        status_code=400,
                        code=ErrorCode.INVALID_IMAGE_FORMAT,
                        message=f"Failed to decode image for view {i}: {e}",
                        suggestion="Ensure image_b64 is a valid base64-encoded PNG.",
                    )

                try:
                    depth_bytes = base64.b64decode(view.depth_b64)
                    # Try zlib decompression first, fall back to raw
                    import zlib as _zlib
                    try:
                        depth_bytes = _zlib.decompress(depth_bytes)
                    except _zlib.error:
                        pass  # Already raw float32 bytes
                    depth_arr = np.frombuffer(depth_bytes, dtype=np.float32).reshape(view.height, view.width)
                    depths_np.append(depth_arr)
                except Exception as e:
                    raise AgentFriendlyError(
                        status_code=400,
                        code=ErrorCode.INVALID_IMAGE_FORMAT,
                        message=f"Failed to decode depth for view {i}: {e}",
                        suggestion="Ensure depth_b64 is base64-encoded float32 bytes (raw or zlib-compressed).",
                    )

                c2w = np.array(view.camtoworld, dtype=np.float64)
                if c2w.shape != (4, 4):
                    raise AgentFriendlyError(
                        status_code=400,
                        code=ErrorCode.INVALID_PARAMETERS,
                        message=f"View {i} camtoworld must be 4x4, got {c2w.shape}",
                        suggestion="Provide a 4x4 camera-to-world matrix.",
                    )
                c2ws_np.append(c2w)

                K = np.array(view.K, dtype=np.float64)
                if K.shape != (3, 3):
                    raise AgentFriendlyError(
                        status_code=400,
                        code=ErrorCode.INVALID_PARAMETERS,
                        message=f"View {i} K must be 3x3, got {K.shape}",
                        suggestion="Provide a 3x3 intrinsic matrix.",
                    )
                Ks_np.append(K)

        if len(images_np) < 2:
            raise AgentFriendlyError(
                status_code=400,
                code=ErrorCode.INVALID_PARAMETERS,
                message=f"Need at least 2 views, got {len(images_np)}",
                suggestion="Upload more views.",
            )

        # Validate view_weights if provided
        view_weights = None
        if request.view_weights is not None:
            if len(request.view_weights) != len(request.views):
                raise AgentFriendlyError(
                    status_code=400,
                    code=ErrorCode.INVALID_PARAMETERS,
                    message=f"view_weights length ({len(request.view_weights)}) must match views length ({len(request.views)})",
                    suggestion="Provide one weight per view, or omit view_weights.",
                )
            view_weights = request.view_weights

        logger.info(f"[{request_id}] Decoded {len(images_np)} views, starting training")

        # Run training
        from models.gsplat_trainer import TrainConfig, train_gsplat

        train_config = TrainConfig(
            num_iterations=request.num_iterations,
            depth_lambda=request.depth_lambda,
        )
        if request.resolution_schedule:
            train_config.resolution_schedule = [tuple(s) for s in request.resolution_schedule]

        # Async mode: launch in background thread, return job_id immediately
        if request.async_mode:
            job_id = request_id
            with _gsplat_jobs_lock:
                _gsplat_jobs[job_id] = {
                    "status": "queued",
                    "progress": 0.0,
                    "num_views": len(images_np),
                    "num_iterations": request.num_iterations,
                }

            thread = threading.Thread(
                target=_run_async_train,
                args=(job_id, images_np, depths_np, c2ws_np, Ks_np, train_config, view_weights),
                daemon=True,
            )
            thread.start()

            logger.info(f"[{request_id}] Async training job launched: {job_id}")

            return GSplatTrainResponse(
                ply_data=None,
                point_count=0,
                format="ply",
                num_views=len(images_np),
                num_iterations=request.num_iterations,
                training_time_ms=0,
                job_id=job_id,
            )

        # Synchronous mode (existing behavior)
        loop = asyncio.get_running_loop()
        train_fn = functools.partial(
            train_gsplat, images_np, depths_np, c2ws_np, Ks_np, train_config
        )

        try:
            ply_bytes = await asyncio.wait_for(
                loop.run_in_executor(None, train_fn),
                timeout=900.0,  # 15 min max (increased from 5 min)
            )
        except asyncio.TimeoutError:
            raise AgentFriendlyError(
                status_code=504,
                code=ErrorCode.TIMEOUT,
                message="gsplat training timed out (900s limit)",
                suggestion="Try with fewer views or fewer iterations, or use async_mode=true.",
            )
        except Exception as e:
            raise AgentFriendlyError(
                status_code=500,
                code=ErrorCode.INFERENCE_FAILED,
                message=f"gsplat training failed: {e}",
                suggestion="Check service logs for details.",
            )

        # Count points from PLY header
        header_end = ply_bytes.find(b"end_header\n")
        header_str = ply_bytes[:header_end].decode("ascii")
        point_count = 0
        for line in header_str.split("\n"):
            if line.startswith("element vertex"):
                point_count = int(line.split()[-1])
                break

        duration_ms = (time.time() - start_time) * 1000
        track_request(request_id, "success", duration_ms)

        # For large PLYs (>20MB), upload to GCS instead of returning inline
        ply_url = None
        ply_b64 = None
        if len(ply_bytes) > 20 * 1024 * 1024 and GCS_ENABLED:
            ply_url = _upload_ply_to_gcs(request_id, ply_bytes)
            if ply_url:
                logger.info(f"[{request_id}] Large PLY ({len(ply_bytes) // 1024}KB) uploaded to GCS")

        if not ply_url:
            ply_b64 = base64.b64encode(ply_bytes).decode("utf-8")

        logger.info(
            f"[{request_id}] gsplat training complete: {point_count} gaussians, "
            f"{len(ply_bytes)} bytes in {duration_ms:.0f}ms"
        )

        return GSplatTrainResponse(
            ply_data=ply_b64,
            ply_url=ply_url,
            point_count=point_count,
            format="ply",
            num_views=len(images_np),
            num_iterations=request.num_iterations,
            training_time_ms=round(duration_ms, 2),
        )

    except (HTTPException, AgentFriendlyError):
        duration_ms = (time.time() - start_time) * 1000
        track_request(request_id, "failed", duration_ms)
        raise
    except Exception as e:
        duration_ms = (time.time() - start_time) * 1000
        error_msg = f"gsplat train failed: {type(e).__name__}: {e}"
        logger.error(f"[{request_id}] {error_msg}")
        track_request(request_id, "failed", duration_ms, error_msg)
        raise AgentFriendlyError(
            status_code=500,
            code=ErrorCode.INTERNAL_ERROR,
            message=error_msg,
            suggestion="Check service logs for details.",
        )


# =============================================================================
# GCS View Staging for Large Training Jobs
# =============================================================================

# Track uploaded view counts per job
_gcs_upload_counts: Dict[str, int] = {}
_gcs_upload_lock = threading.Lock()


def _gcs_views_prefix(job_id: str) -> str:
    """GCS prefix for staged views: jobs/{job_id}/views/"""
    return f"jobs/{job_id}/views"


def _upload_view_to_gcs(job_id: str, view_index: int, view: GSplatViewData) -> bool:
    """Upload a single view's data to GCS as individual blobs.

    Layout:
        jobs/{job_id}/views/{idx}_image.jpg   (decoded image bytes)
        jobs/{job_id}/views/{idx}_depth.bin   (raw depth bytes, possibly zlib)
        jobs/{job_id}/views/{idx}_meta.json   (camtoworld, K, width, height)
    """
    client = get_gcs_client()
    if client is None:
        return False

    prefix = _gcs_views_prefix(job_id)
    bucket = client.bucket(GCS_BUCKET)

    try:
        # Image
        img_bytes = base64.b64decode(view.image_b64)
        blob_img = bucket.blob(f"{prefix}/{view_index:04d}_image.jpg")
        blob_img.upload_from_string(img_bytes, content_type="image/jpeg")

        # Depth (keep as-is, possibly zlib-compressed)
        depth_bytes = base64.b64decode(view.depth_b64)
        blob_depth = bucket.blob(f"{prefix}/{view_index:04d}_depth.bin")
        blob_depth.upload_from_string(depth_bytes, content_type="application/octet-stream")

        # Metadata
        meta = {
            "camtoworld": view.camtoworld,
            "K": view.K,
            "width": view.width,
            "height": view.height,
        }
        blob_meta = bucket.blob(f"{prefix}/{view_index:04d}_meta.json")
        blob_meta.upload_from_string(
            json.dumps(meta).encode("utf-8"),
            content_type="application/json",
        )
        return True
    except Exception as e:
        logger.error(f"GCS upload failed for job {job_id} view {view_index}: {e}")
        return False


def _download_views_from_gcs(job_id: str):
    """Download all staged views from GCS.

    Returns (images_np, depths_np, c2ws_np, Ks_np) or raises RuntimeError.
    """
    client = get_gcs_client()
    if client is None:
        raise RuntimeError("GCS client not available")

    prefix = _gcs_views_prefix(job_id)
    bucket = client.bucket(GCS_BUCKET)

    # List all meta blobs to discover view count
    meta_blobs = sorted(
        bucket.list_blobs(prefix=f"{prefix}/", delimiter="/"),
        key=lambda b: b.name,
    )
    meta_blobs = [b for b in meta_blobs if b.name.endswith("_meta.json")]

    if not meta_blobs:
        raise RuntimeError(f"No views found in GCS at gs://{GCS_BUCKET}/{prefix}/")

    import zlib as _zlib

    images_np = []
    depths_np = []
    c2ws_np = []
    Ks_np = []

    for meta_blob in meta_blobs:
        # Parse index from blob name: .../0003_meta.json -> 0003
        idx_str = meta_blob.name.rsplit("/", 1)[-1].replace("_meta.json", "")

        # Download meta
        meta = json.loads(meta_blob.download_as_bytes())
        w, h = meta["width"], meta["height"]

        # Download image
        img_blob = bucket.blob(f"{prefix}/{idx_str}_image.jpg")
        img_bytes = img_blob.download_as_bytes()
        img = Image.open(BytesIO(img_bytes)).convert("RGB")
        images_np.append(np.array(img))

        # Download depth
        depth_blob = bucket.blob(f"{prefix}/{idx_str}_depth.bin")
        depth_bytes = depth_blob.download_as_bytes()
        try:
            depth_bytes = _zlib.decompress(depth_bytes)
        except _zlib.error:
            pass  # Already raw
        depths_np.append(np.frombuffer(depth_bytes, dtype=np.float32).reshape(h, w))

        c2ws_np.append(np.array(meta["camtoworld"], dtype=np.float64))
        Ks_np.append(np.array(meta["K"], dtype=np.float64))

    logger.info(f"Downloaded {len(images_np)} views from GCS for job {job_id}")
    return images_np, depths_np, c2ws_np, Ks_np


def _upload_ply_to_gcs(job_id: str, ply_bytes: bytes) -> Optional[str]:
    """Upload trained PLY to GCS and return public URL."""
    filename = f"jobs/{job_id}/scene.ply"
    return upload_to_gcs(ply_bytes, filename, content_type="application/octet-stream")


@app.post("/gsplat/upload-views", response_model=GSplatUploadViewsResponse, tags=["Terrain"])
async def gsplat_upload_views(request: GSplatUploadViewsRequest, _api_key: str = Depends(verify_api_key)):
    """
    Upload a chunk of views to GCS for later training.

    For large training jobs (200+ views), uploading all views inline in a single
    POST /gsplat/train request can exceed the 32MB body limit. Instead:

    1. Split views into chunks of ~20 views each
    2. POST each chunk to this endpoint with the same job_id
    3. Once all chunks are uploaded, POST /gsplat/train with gcs_job_id=<job_id>

    Views are stored at gs://{bucket}/jobs/{job_id}/views/{idx}_*.

    **Parameters:**
    - **job_id**: Client-generated job ID (e.g. uuid4 hex)
    - **views**: List of views in this chunk
    - **chunk_index**: 0-based chunk index
    - **total_chunks**: Total chunks expected
    """
    request_id = str(uuid.uuid4())[:8]

    if not request.views:
        raise AgentFriendlyError(
            status_code=400,
            code=ErrorCode.INVALID_PARAMETERS,
            message="No views in chunk",
            suggestion="Provide at least 1 view per chunk.",
        )

    if not GCS_ENABLED:
        raise AgentFriendlyError(
            status_code=503,
            code=ErrorCode.INTERNAL_ERROR,
            message="GCS is not enabled on this server",
            suggestion="Set GCS_ENABLED=true and configure GCS credentials.",
        )

    # Compute global view offset for this chunk
    with _gcs_upload_lock:
        base_index = _gcs_upload_counts.get(request.job_id, 0)

    logger.info(
        f"[{request_id}] Uploading chunk {request.chunk_index}/{request.total_chunks} "
        f"for job {request.job_id}: {len(request.views)} views (base_index={base_index})"
    )

    # Upload views to GCS
    uploaded = 0
    for i, view in enumerate(request.views):
        view_index = base_index + i
        if _upload_view_to_gcs(request.job_id, view_index, view):
            uploaded += 1
        else:
            raise AgentFriendlyError(
                status_code=500,
                code=ErrorCode.INTERNAL_ERROR,
                message=f"Failed to upload view {view_index} to GCS",
                suggestion="Check GCS credentials and bucket permissions.",
            )

    # Update count
    with _gcs_upload_lock:
        _gcs_upload_counts[request.job_id] = base_index + uploaded
        total_uploaded = _gcs_upload_counts[request.job_id]

    logger.info(
        f"[{request_id}] Chunk {request.chunk_index} uploaded: "
        f"{uploaded} views, {total_uploaded} total for job {request.job_id}"
    )

    return GSplatUploadViewsResponse(
        job_id=request.job_id,
        chunk_index=request.chunk_index,
        views_in_chunk=uploaded,
        total_uploaded=total_uploaded,
        gcs_prefix=f"gs://{GCS_BUCKET}/{_gcs_views_prefix(request.job_id)}",
    )


# =============================================================================
# gsplat Async Job Store
# =============================================================================

# In-memory job store for async training. In production, use Redis or a DB.
_gsplat_jobs: Dict[str, Dict[str, Any]] = {}
_gsplat_jobs_lock = threading.Lock()


def _upload_progress_to_gcs(job_id: str, progress_data: dict) -> None:
    """Upload training progress JSON to GCS for monitoring."""
    if not GCS_ENABLED:
        return
    import json as _json
    try:
        data_bytes = _json.dumps(progress_data).encode("utf-8")
        upload_to_gcs(data_bytes, f"jobs/{job_id}/progress.json", content_type="application/json")
    except Exception as e:
        logger.debug(f"[job:{job_id}] Progress upload failed: {e}")


def _run_async_train(job_id: str, images_np, depths_np, c2ws_np, Ks_np, train_config, view_weights):
    """Background thread function for async gsplat training."""
    import traceback as _tb
    start_time = time.time()
    try:
        with _gsplat_jobs_lock:
            _gsplat_jobs[job_id]["status"] = "running"

        from models.gsplat_trainer import train_gsplat

        # Set up progress callback that writes to GCS
        _last_progress_upload = [0.0]  # mutable for closure

        def _progress_cb(step, loss, n_gaussians):
            now = time.time()
            # Upload at most every 30 seconds
            if now - _last_progress_upload[0] < 30.0:
                return
            _last_progress_upload[0] = now
            elapsed = now - start_time
            progress = step / max(train_config.num_iterations, 1)
            with _gsplat_jobs_lock:
                _gsplat_jobs[job_id]["progress"] = progress
            _upload_progress_to_gcs(job_id, {
                "job_id": job_id,
                "status": "running",
                "step": step,
                "total_steps": train_config.num_iterations,
                "progress": round(progress, 4),
                "loss": round(loss, 6),
                "n_gaussians": n_gaussians,
                "elapsed_s": round(elapsed, 1),
            })

        train_config.progress_callback = _progress_cb

        ply_bytes = train_gsplat(images_np, depths_np, c2ws_np, Ks_np, train_config)

        # Count points from PLY header
        header_end = ply_bytes.find(b"end_header\n")
        header_str = ply_bytes[:header_end].decode("ascii")
        point_count = 0
        for line in header_str.split("\n"):
            if line.startswith("element vertex"):
                point_count = int(line.split()[-1])
                break

        duration_ms = (time.time() - start_time) * 1000

        # Upload PLY to GCS (avoids holding large PLY in memory and
        # avoids 32MB response limit when polling job status)
        ply_url = None
        if GCS_ENABLED:
            ply_url = _upload_ply_to_gcs(job_id, ply_bytes)
            if ply_url:
                logger.info(f"[job:{job_id}] PLY uploaded to GCS: {ply_url}")

        # Store base64 inline only if GCS upload failed (fallback)
        ply_b64 = None
        if not ply_url:
            ply_b64 = base64.b64encode(ply_bytes).decode("utf-8")

        with _gsplat_jobs_lock:
            _gsplat_jobs[job_id].update({
                "status": "completed",
                "progress": 1.0,
                "ply_data": ply_b64,
                "ply_url": ply_url,
                "point_count": point_count,
                "training_time_ms": round(duration_ms, 2),
            })

        logger.info(f"[job:{job_id}] Async training complete: {point_count} gaussians in {duration_ms:.0f}ms")

    except Exception as e:
        duration_ms = (time.time() - start_time) * 1000
        error_msg = f"{type(e).__name__}: {e}"
        logger.error(f"[job:{job_id}] Async training failed: {error_msg}")
        with _gsplat_jobs_lock:
            _gsplat_jobs[job_id].update({
                "status": "failed",
                "error": error_msg,
                "training_time_ms": round(duration_ms, 2),
            })


@app.get("/gsplat/jobs/{job_id}", response_model=GSplatJobStatus, tags=["Terrain"])
async def gsplat_job_status(job_id: str, _api_key: str = Depends(verify_api_key)):
    """
    Check the status of an async gsplat training job.

    Returns the job status, progress, and results (when completed).
    Poll this endpoint until status is 'completed' or 'failed'.
    """
    with _gsplat_jobs_lock:
        job = _gsplat_jobs.get(job_id)

    if job is None:
        raise AgentFriendlyError(
            status_code=404,
            code=ErrorCode.INVALID_PARAMETERS,
            message=f"Job {job_id} not found",
            suggestion="Check the job_id returned from POST /gsplat/train with async_mode=true.",
        )

    return GSplatJobStatus(
        job_id=job_id,
        status=job["status"],
        progress=job.get("progress", 0.0),
        point_count=job.get("point_count"),
        ply_data=job.get("ply_data"),
        ply_url=job.get("ply_url"),
        training_time_ms=job.get("training_time_ms"),
        error=job.get("error"),
    )


# =============================================================================
# gsplat Iterative Training
# =============================================================================

@app.post("/gsplat/train-iterative", response_model=GSplatIterativeResponse, tags=["Terrain"])
async def gsplat_train_iterative(request: GSplatIterativeRequest, _api_key: str = Depends(verify_api_key)):
    """
    Multi-pass iterative gsplat training with checkpoint saving.

    Runs multiple training passes, saving intermediate checkpoints to GCS.
    Between passes, the strategy can adjust view weights based on quality.
    Always runs asynchronously — poll /gsplat/jobs/{job_id} for status.

    **Workflow:**
    1. Upload views via /gsplat/upload-views (for large datasets) or inline
    2. POST to this endpoint
    3. Poll /gsplat/jobs/{job_id} until completed
    4. Checkpoints available at gs://bucket/jobs/{job_id}/checkpoint_pass{N}.ply

    **Parameters:**
    - **views / gcs_job_id**: Training views (inline or GCS)
    - **num_passes**: Number of training passes (default 3)
    - **iterations_per_pass**: Iterations per pass (default 7000)
    - **save_checkpoints**: Save intermediate PLYs to GCS
    """
    request_id = str(uuid.uuid4())[:8]

    # Validate inputs
    if not request.views and not request.gcs_job_id:
        raise AgentFriendlyError(
            status_code=400,
            code=ErrorCode.INVALID_PARAMETERS,
            message="Provide either 'views' or 'gcs_job_id'.",
            suggestion="Upload views via /gsplat/upload-views first.",
        )

    # Load views
    if request.gcs_job_id:
        try:
            images_np, depths_np, c2ws_np, Ks_np = _download_views_from_gcs(request.gcs_job_id)
        except Exception as e:
            raise AgentFriendlyError(
                status_code=400,
                code=ErrorCode.INVALID_PARAMETERS,
                message=f"Failed to load views from GCS: {e}",
            )
    else:
        if len(request.views) < 2:
            raise AgentFriendlyError(
                status_code=400,
                code=ErrorCode.INVALID_PARAMETERS,
                message=f"Need at least 2 views, got {len(request.views)}",
            )
        # Decode inline views (reuse existing decode logic)
        import zlib as _zlib
        images_np, depths_np, c2ws_np, Ks_np = [], [], [], []
        for i, view in enumerate(request.views):
            img_bytes = base64.b64decode(view.image_b64)
            img = Image.open(BytesIO(img_bytes)).convert("RGB")
            images_np.append(np.array(img))

            depth_bytes = base64.b64decode(view.depth_b64)
            try:
                depth_bytes = _zlib.decompress(depth_bytes)
            except _zlib.error:
                pass
            depths_np.append(np.frombuffer(depth_bytes, dtype=np.float32).reshape(view.height, view.width))
            c2ws_np.append(np.array(view.camtoworld, dtype=np.float64))
            Ks_np.append(np.array(view.K, dtype=np.float64))

    if len(images_np) < 2:
        raise AgentFriendlyError(
            status_code=400,
            code=ErrorCode.INVALID_PARAMETERS,
            message=f"Need at least 2 views, got {len(images_np)}",
        )

    # Validate view_weights
    view_weights = None
    if request.view_weights is not None:
        if len(request.view_weights) != len(images_np):
            raise AgentFriendlyError(
                status_code=400,
                code=ErrorCode.INVALID_PARAMETERS,
                message=f"view_weights length mismatch: {len(request.view_weights)} vs {len(images_np)} views",
            )
        view_weights = request.view_weights

    # Launch async job
    job_id = request_id
    with _gsplat_jobs_lock:
        _gsplat_jobs[job_id] = {
            "status": "queued",
            "progress": 0.0,
            "num_views": len(images_np),
            "num_passes": request.num_passes,
            "iterations_per_pass": request.iterations_per_pass,
        }

    thread = threading.Thread(
        target=_run_iterative_train,
        args=(job_id, images_np, depths_np, c2ws_np, Ks_np),
        kwargs={
            "num_passes": request.num_passes,
            "iterations_per_pass": request.iterations_per_pass,
            "depth_lambda": request.depth_lambda,
            "view_weights": view_weights,
            "save_checkpoints": request.save_checkpoints,
        },
        daemon=True,
    )
    thread.start()

    logger.info(f"[{request_id}] Iterative training launched: {request.num_passes} passes x {request.iterations_per_pass} iters")

    return GSplatIterativeResponse(
        job_id=job_id,
        status="queued",
        num_passes=request.num_passes,
        iterations_per_pass=request.iterations_per_pass,
        num_views=len(images_np),
    )


def _run_iterative_train(
    job_id, images_np, depths_np, c2ws_np, Ks_np, *,
    num_passes, iterations_per_pass, depth_lambda, view_weights, save_checkpoints,
):
    """Background thread for iterative training."""
    start_time = time.time()
    try:
        with _gsplat_jobs_lock:
            _gsplat_jobs[job_id]["status"] = "running"

        from models.gsplat_trainer import TrainConfig, train_gsplat_iterative

        train_config = TrainConfig(
            num_iterations=iterations_per_pass,
            depth_lambda=depth_lambda,
        )
        if view_weights:
            train_config.view_weights = view_weights

        def checkpoint_cb(pass_idx, ply_bytes, metrics):
            progress = (pass_idx + 1) / num_passes
            with _gsplat_jobs_lock:
                _gsplat_jobs[job_id]["progress"] = progress
                _gsplat_jobs[job_id]["current_pass"] = pass_idx + 1

            # Upload progress metrics to GCS
            elapsed = time.time() - start_time
            _upload_progress_to_gcs(job_id, {
                "job_id": job_id,
                "status": "running",
                "mode": "iterative",
                "current_pass": pass_idx + 1,
                "total_passes": num_passes,
                "progress": round(progress, 4),
                "n_gaussians": metrics.get("n_gaussians", 0),
                "avg_loss": metrics.get("avg_loss", 0),
                "elapsed_s": round(elapsed, 1),
            })

            # Upload checkpoint to GCS
            if save_checkpoints and GCS_ENABLED:
                ckpt_url = upload_to_gcs(
                    ply_bytes,
                    f"jobs/{job_id}/checkpoint_pass{pass_idx + 1}.ply",
                    content_type="application/octet-stream",
                )
                if ckpt_url:
                    logger.info(f"[job:{job_id}] Pass {pass_idx + 1} checkpoint: {ckpt_url}")

        ply_bytes = train_gsplat_iterative(
            images_np, depths_np, c2ws_np, Ks_np,
            config=train_config,
            num_passes=num_passes,
            iterations_per_pass=iterations_per_pass,
            checkpoint_callback=checkpoint_cb,
        )

        # Count points
        header_end = ply_bytes.find(b"end_header\n")
        header_str = ply_bytes[:header_end].decode("ascii")
        point_count = 0
        for line in header_str.split("\n"):
            if line.startswith("element vertex"):
                point_count = int(line.split()[-1])
                break

        duration_ms = (time.time() - start_time) * 1000

        # Upload final PLY to GCS
        ply_url = None
        ply_b64 = None
        if GCS_ENABLED:
            ply_url = _upload_ply_to_gcs(job_id, ply_bytes)

        if not ply_url:
            ply_b64 = base64.b64encode(ply_bytes).decode("utf-8")

        with _gsplat_jobs_lock:
            _gsplat_jobs[job_id].update({
                "status": "completed",
                "progress": 1.0,
                "ply_data": ply_b64,
                "ply_url": ply_url,
                "point_count": point_count,
                "training_time_ms": round(duration_ms, 2),
            })

        logger.info(f"[job:{job_id}] Iterative training complete: {point_count} gaussians in {duration_ms:.0f}ms")

    except Exception as e:
        duration_ms = (time.time() - start_time) * 1000
        error_msg = f"{type(e).__name__}: {e}"
        logger.error(f"[job:{job_id}] Iterative training failed: {error_msg}")
        with _gsplat_jobs_lock:
            _gsplat_jobs[job_id].update({
                "status": "failed",
                "error": error_msg,
                "training_time_ms": round(duration_ms, 2),
            })


# =============================================================================
# DA3 Feed-Forward 3DGS
# =============================================================================

@app.post("/da3/gs", response_model=DA3GSResponse, tags=["Terrain"])
async def da3_gs(request: DA3GSRequest, _api_key: str = Depends(verify_api_key)):
    """
    Generate 3D Gaussian Splats from multi-view images using DA3 feed-forward.

    Uses DA3NESTED-GIANT-LARGE with infer_gs=True for instant (~5-10s) 3DGS
    prediction. No iterative optimization — single forward pass.

    **Trade-off:** Lower quality than gsplat optimization (PSNR ~21 vs 25-35)
    but dramatically faster and simpler.

    **Parameters:**
    - **views**: List of views with images and camera parameters (no depth needed)
    - **output_format**: Output format (currently only 'ply')

    **Response:**
    - **ply_data**: Base64-encoded binary PLY file
    - **point_count**: Number of gaussians
    - **inference_time_ms**: Inference duration
    """
    request_id = str(uuid.uuid4())[:8]
    start_time = time.time()

    logger.info(f"[{request_id}] DA3 GS request: {len(request.views)} views")

    try:
        if not request.views:
            raise AgentFriendlyError(
                status_code=400,
                code=ErrorCode.INVALID_PARAMETERS,
                message="No views provided",
                suggestion="Provide at least 1 view with image and camera parameters.",
            )

        if request.output_format != "ply":
            raise AgentFriendlyError(
                status_code=400,
                code=ErrorCode.INVALID_PARAMETERS,
                message=f"Unsupported output format: {request.output_format}",
                suggestion="Use output_format='ply'.",
            )

        # Decode views
        images_np = []
        c2ws_np = []
        Ks_np = []

        for i, view in enumerate(request.views):
            try:
                img_bytes = base64.b64decode(view.image_b64)
                img = Image.open(BytesIO(img_bytes)).convert("RGB")
                images_np.append(np.array(img))
            except Exception as e:
                raise AgentFriendlyError(
                    status_code=400,
                    code=ErrorCode.INVALID_IMAGE_FORMAT,
                    message=f"Failed to decode image for view {i}: {e}",
                    suggestion="Ensure image_b64 is a valid base64-encoded JPEG/PNG.",
                )

            c2w = np.array(view.camtoworld, dtype=np.float64)
            if c2w.shape != (4, 4):
                raise AgentFriendlyError(
                    status_code=400,
                    code=ErrorCode.INVALID_PARAMETERS,
                    message=f"View {i} camtoworld must be 4x4, got {c2w.shape}",
                    suggestion="Provide a 4x4 camera-to-world matrix.",
                )
            c2ws_np.append(c2w)

            K = np.array(view.K, dtype=np.float64)
            if K.shape != (3, 3):
                raise AgentFriendlyError(
                    status_code=400,
                    code=ErrorCode.INVALID_PARAMETERS,
                    message=f"View {i} K must be 3x3, got {K.shape}",
                    suggestion="Provide a 3x3 intrinsic matrix.",
                )
            Ks_np.append(K)

        logger.info(f"[{request_id}] Decoded {len(images_np)} views, starting DA3 GS inference")

        # Run inference
        from models.da3_gs import predict_gs

        loop = asyncio.get_running_loop()
        predict_fn = functools.partial(
            predict_gs, images_np, c2ws_np, Ks_np,
            max_gaussians=request.max_gaussians,
        )

        try:
            ply_bytes = await asyncio.wait_for(
                loop.run_in_executor(None, predict_fn),
                timeout=300.0,  # 5 min (first call downloads model weights)
            )
        except asyncio.TimeoutError:
            raise AgentFriendlyError(
                status_code=504,
                code=ErrorCode.TIMEOUT,
                message="DA3 GS inference timed out (300s limit)",
                suggestion="First call downloads the model (~2 min). Retry if model was still loading.",
            )
        except Exception as e:
            raise AgentFriendlyError(
                status_code=500,
                code=ErrorCode.INFERENCE_FAILED,
                message=f"DA3 GS inference failed: {e}",
                suggestion="Check service logs for details.",
            )

        # Count points from PLY header (before compression)
        point_count = 0
        header_end = ply_bytes.find(b"end_header\n")
        if header_end >= 0:
            header_str = ply_bytes[:header_end].decode("ascii", errors="replace")
            for line in header_str.split("\n"):
                if line.startswith("element vertex"):
                    point_count = int(line.split()[-1])
                    break

        # Compress PLY to fit within Cloud Run's 32MB response limit
        import zlib as _zlib
        compressed = _zlib.compress(ply_bytes, level=6)
        logger.info(f"[{request_id}] PLY compressed: {len(ply_bytes):,} -> {len(compressed):,} bytes")
        ply_b64 = base64.b64encode(compressed).decode("utf-8")

        duration_ms = (time.time() - start_time) * 1000
        track_request(request_id, "success", duration_ms)

        logger.info(
            f"[{request_id}] DA3 GS complete: {point_count} gaussians, "
            f"{len(ply_bytes)} bytes in {duration_ms:.0f}ms"
        )

        return DA3GSResponse(
            ply_data=ply_b64,
            point_count=point_count,
            format="ply",
            num_views=len(images_np),
            inference_time_ms=round(duration_ms, 2),
        )

    except (HTTPException, AgentFriendlyError):
        duration_ms = (time.time() - start_time) * 1000
        track_request(request_id, "failed", duration_ms)
        raise
    except Exception as e:
        duration_ms = (time.time() - start_time) * 1000
        error_msg = f"DA3 GS failed: {type(e).__name__}: {e}"
        logger.error(f"[{request_id}] {error_msg}")
        track_request(request_id, "failed", duration_ms, error_msg)
        raise AgentFriendlyError(
            status_code=500,
            code=ErrorCode.INTERNAL_ERROR,
            message=error_msg,
            suggestion="Check service logs for details.",
        )


# =============================================================================
# Music Generation with ACE-Step
# =============================================================================

@app.post("/generate-music", response_model=MusicGenerationResponse, tags=["Audio"])
async def generate_music(request: MusicGenerationRequest, _api_key: str = Depends(verify_api_key)):
    """
    Generate music from a text prompt using ACE-Step 1.5.

    This endpoint generates AI music from text descriptions and optional lyrics.
    It uses the ACE-Step 1.5 model for high-quality audio generation.

    **Parameters:**
    - **prompt**: Text description of the music (required, max 512 chars)
    - **lyrics**: Optional lyrics for vocal generation (max 4096 chars)
    - **instrumental**: If true, generate instrumental only (ignore lyrics)
    - **duration_seconds**: Length of audio (10-600 seconds, default 30)
    - **bpm**: Tempo in beats per minute (30-300, optional)
    - **key_scale**: Musical key like "C major" or "A minor" (optional)
    - **inference_steps**: Quality/speed tradeoff (8=fast, 50=quality)
    - **guidance_scale**: How closely to follow prompt (1-20, default 7)
    - **seed**: Random seed for reproducibility (-1 for random)
    - **output_format**: Audio format - mp3, wav, or flac
    - **return_url**: If true, upload to GCS and return URL

    **Response:**
    - **audio_data**: Base64-encoded audio (or null if return_url=true)
    - **audio_url**: GCS URL (or null if return_url=false)
    - **duration_seconds**: Actual duration of generated audio
    - **sample_rate**: Audio sample rate (48000 Hz)
    - **seed_used**: Seed for reproducibility

    **Cold Start Warning:**
    First request loads the model (30-60 seconds). Check `/health` for status.

    **Error Codes:**
    - `INVALID_AUDIO_PARAMS`: Invalid generation parameters
    - `GENERATION_TIMEOUT`: Generation took too long
    - `MODEL_NOT_LOADED`: ACE-Step model failed to load
    - `INFERENCE_FAILED`: Model error during generation
    """
    request_id = str(uuid.uuid4())[:8]
    start_time = time.time()
    error_msg = None

    logger.info(f"[{request_id}] Music generation request: prompt='{request.prompt[:50]}...'")

    try:
        # Load ACE-Step model if not already loaded
        try:
            ace_model = get_loaded_ace_step_model()
        except Exception as e:
            error_msg = f"ACE-Step model failed to load: {str(e)}"
            logger.error(f"[{request_id}] {error_msg}")
            raise AgentFriendlyError(
                status_code=503,
                code=ErrorCode.MODEL_NOT_LOADED,
                message=error_msg,
                suggestion="Check service logs or redeploy the service.",
            )

        # Build and validate parameters
        try:
            from models.ace_step import MusicGenerationParams, VALID_KEYS

            # Validate key_scale if provided
            if request.key_scale is not None and request.key_scale not in VALID_KEYS:
                raise AgentFriendlyError(
                    status_code=400,
                    code=ErrorCode.INVALID_AUDIO_PARAMS,
                    message=f"Invalid key_scale: '{request.key_scale}'",
                    details={"valid_keys": VALID_KEYS},
                    suggestion=f"Use one of: {', '.join(VALID_KEYS[:6])}...",
                )

            params = MusicGenerationParams(
                prompt=request.prompt,
                lyrics=request.lyrics,
                instrumental=request.instrumental,
                duration_seconds=request.duration_seconds,
                bpm=request.bpm,
                key_scale=request.key_scale,
                inference_steps=request.inference_steps,
                guidance_scale=request.guidance_scale,
                seed=request.seed,
            )
        except ValueError as e:
            error_msg = f"Invalid parameters: {str(e)}"
            logger.warning(f"[{request_id}] {error_msg}")
            raise AgentFriendlyError(
                status_code=400,
                code=ErrorCode.INVALID_AUDIO_PARAMS,
                message=error_msg,
                suggestion="Check parameter values and ranges.",
            )

        # Validate output format
        if request.output_format not in ("mp3", "wav", "flac"):
            raise AgentFriendlyError(
                status_code=400,
                code=ErrorCode.INVALID_AUDIO_PARAMS,
                message=f"Invalid output_format: '{request.output_format}'",
                details={"valid_formats": ["mp3", "wav", "flac"]},
                suggestion="Use mp3, wav, or flac.",
            )

        # Run generation in executor with timeout
        # Timeout = 60s base + duration_seconds (generation roughly takes 1x-2x real-time)
        timeout_seconds = 60 + request.duration_seconds

        loop = asyncio.get_running_loop()
        generate_fn = functools.partial(
            ace_model.generate, params, request.output_format
        )

        try:
            audio_bytes, metadata = await asyncio.wait_for(
                loop.run_in_executor(None, generate_fn),
                timeout=timeout_seconds,
            )
        except asyncio.TimeoutError:
            error_msg = f"Generation timed out after {timeout_seconds}s"
            logger.error(f"[{request_id}] {error_msg}")
            raise AgentFriendlyError(
                status_code=504,
                code=ErrorCode.GENERATION_TIMEOUT,
                message=error_msg,
                details={"timeout_seconds": timeout_seconds},
                suggestion="Try shorter duration or fewer inference steps.",
            )
        except Exception as e:
            error_msg = f"Generation failed: {type(e).__name__}: {str(e)}"
            logger.error(f"[{request_id}] {error_msg}")
            raise AgentFriendlyError(
                status_code=500,
                code=ErrorCode.INFERENCE_FAILED,
                message=error_msg,
                suggestion="Check service logs for details.",
            )

        # Prepare response
        audio_data = None
        audio_url = None

        if request.return_url and GCS_ENABLED:
            # Upload to GCS
            date_str = datetime.now().strftime("%Y-%m-%d")
            filename = f"music/{date_str}/{request_id}.{request.output_format}"
            content_type = {
                "mp3": "audio/mpeg",
                "wav": "audio/wav",
                "flac": "audio/flac",
            }.get(request.output_format, "audio/mpeg")

            audio_url = upload_to_gcs(audio_bytes, filename, content_type)
            if audio_url is None:
                # GCS failed, fall back to base64
                logger.warning(f"[{request_id}] GCS upload failed, returning base64")
                audio_data = base64.b64encode(audio_bytes).decode("utf-8")
        else:
            audio_data = base64.b64encode(audio_bytes).decode("utf-8")

        duration_ms = (time.time() - start_time) * 1000
        track_request(request_id, "success", duration_ms)

        logger.info(f"[{request_id}] Music generation complete: {metadata['duration_seconds']}s in {duration_ms:.0f}ms")

        return MusicGenerationResponse(
            audio_data=audio_data,
            audio_url=audio_url,
            duration_seconds=metadata["duration_seconds"],
            sample_rate=metadata["sample_rate"],
            format=request.output_format,
            seed_used=metadata["seed_used"],
            generation_time_ms=round(duration_ms, 2),
            request_id=request_id,
        )

    except (HTTPException, AgentFriendlyError):
        duration_ms = (time.time() - start_time) * 1000
        track_request(request_id, "failed", duration_ms, error_msg)
        raise
    except Exception as e:
        duration_ms = (time.time() - start_time) * 1000
        error_msg = f"Unexpected error: {type(e).__name__}: {str(e)}"
        logger.error(f"[{request_id}] {error_msg}")
        track_request(request_id, "failed", duration_ms, error_msg)
        raise AgentFriendlyError(
            status_code=500,
            code=ErrorCode.INTERNAL_ERROR,
            message=error_msg,
            suggestion="Check service logs for details.",
        )


# =============================================================================
# SAM3 Segmentation Endpoint
# =============================================================================

# Global SAM3 model instance - loaded lazily
sam3_model = None
sam3_model_lock = threading.Lock()
sam3_model_loading = False
sam3_model_error = None


def get_loaded_sam3_model():
    """Get the SAM3 model, loading it if necessary (lazy loading)."""
    global sam3_model, sam3_model_loading, sam3_model_error

    if sam3_model is not None:
        return sam3_model

    with sam3_model_lock:
        if sam3_model is not None:
            return sam3_model

        logger.info("Loading SAM3 model...")
        sam3_model_loading = True
        sam3_model_error = None
        try:
            from models.sam3_seg import SAM3Model
            m = SAM3Model()
            m.load()
            logger.info("SAM3 model ready!")
            globals()['sam3_model'] = m
            return m
        except Exception as e:
            sam3_model_error = e
            logger.error(f"Failed to load SAM3 model: {e}")
            raise
        finally:
            sam3_model_loading = False


class SegmentRequest(PydanticModel):
    """Request for SAM3 segmentation."""
    image_url: str = Field(description="URL or data-URI of image to segment")
    params: Dict[str, Any] = Field(
        default={},
        description="Segmentation parameters (min_area, prompts, etc.)",
    )


@app.post("/segment", tags=["Segmentation"])
async def segment_image(request: SegmentRequest, _api_key: str = Depends(verify_api_key)):
    """
    Segment an image using SAM3 (Segment Anything 3).

    Returns a list of masks with metadata (area, bbox, IoU score, class_label).

    **Request:** Image URL + optional min_area / prompts parameters.
    **Response:** List of masks as base64-encoded packed-bit arrays.
    """
    request_id = str(uuid.uuid4())[:8]
    start_time = time.time()

    logger.info(f"[{request_id}] Segment request")

    try:
        m = get_loaded_sam3_model()
    except Exception as e:
        raise AgentFriendlyError(
            status_code=503,
            code=ErrorCode.MODEL_NOT_LOADED,
            message=f"SAM3 model failed to load: {e}",
            suggestion="Check service logs or redeploy.",
        )

    try:
        # Download or decode image
        if request.image_url.startswith("data:"):
            try:
                header, b64data = request.image_url.split(",", 1)
                image_data = base64.b64decode(b64data)
            except Exception as e:
                raise AgentFriendlyError(
                    status_code=400,
                    code=ErrorCode.INVALID_IMAGE_URL,
                    message=f"Invalid data URI: {str(e)}",
                    suggestion="Use format: data:image/png;base64,<base64data>",
                )
        else:
            headers = {"User-Agent": "ModelPlayground/1.0"}
            async with httpx.AsyncClient() as client:
                response = await client.get(request.image_url, timeout=60.0, follow_redirects=True, headers=headers)
                response.raise_for_status()
                image_data = response.content

        image = Image.open(BytesIO(image_data)).convert("RGB")
        result = m.predict(image, **request.params)

        duration_ms = (time.time() - start_time) * 1000
        track_request(request_id, "success", duration_ms)
        logger.info(f"[{request_id}] Segmentation complete: {len(result.get('masks', []))} masks in {duration_ms:.0f}ms")

        return {"model": "sam3", "result": result}

    except (HTTPException, AgentFriendlyError):
        duration_ms = (time.time() - start_time) * 1000
        track_request(request_id, "failed", duration_ms)
        raise
    except Exception as e:
        duration_ms = (time.time() - start_time) * 1000
        error_msg = f"Segmentation failed: {type(e).__name__}: {e}"
        logger.error(f"[{request_id}] {error_msg}")
        track_request(request_id, "failed", duration_ms, error_msg)
        raise AgentFriendlyError(
            status_code=500,
            code=ErrorCode.INFERENCE_FAILED,
            message=error_msg,
            suggestion="Check input data and service logs.",
        )


# =============================================================================
# RI3D Repair/Inpaint Endpoints
# =============================================================================

# Global RI3D model instance - loaded lazily
ri3d_model = None
ri3d_model_lock = threading.Lock()
ri3d_model_loading = False
ri3d_model_error = None


def get_loaded_ri3d_model():
    """Get the RI3D model, loading it if necessary (lazy loading)."""
    global ri3d_model, ri3d_model_loading, ri3d_model_error

    if ri3d_model is not None:
        return ri3d_model

    with ri3d_model_lock:
        if ri3d_model is not None:
            return ri3d_model

        logger.info("Loading RI3D model...")
        ri3d_model_loading = True
        ri3d_model_error = None
        try:
            from models.ri3d import RI3DModel
            m = RI3DModel()
            m.load()
            logger.info("RI3D model ready!")
            globals()['ri3d_model'] = m
            return m
        except Exception as e:
            ri3d_model_error = e
            logger.error(f"Failed to load RI3D model: {e}")
            raise
        finally:
            ri3d_model_loading = False


class RI3DRequest(PydanticModel):
    """Request for RI3D repair or inpaint."""
    image: str = Field(description="Base64-encoded image (JPEG or raw uint8)")
    image_shape: List[int] = Field(description="Shape of the image array [H, W, 3]")
    image_encoding: Optional[str] = Field(default=None, description="Image encoding: 'jpeg' or None (raw)")
    mode: str = Field(default="repair", description="Operation mode: repair or inpaint")
    # Conditioning buffers (optional, base64-encoded)
    buffer_rgb: Optional[str] = Field(default=None, description="Base64 conditioning RGB")
    buffer_rgb_shape: Optional[List[int]] = Field(default=None)
    buffer_rgb_dtype: Optional[str] = Field(default=None)
    buffer_depth: Optional[str] = Field(default=None, description="Base64 conditioning depth")
    buffer_depth_shape: Optional[List[int]] = Field(default=None)
    buffer_depth_dtype: Optional[str] = Field(default=None)
    buffer_normal: Optional[str] = Field(default=None, description="Base64 conditioning normals")
    buffer_normal_shape: Optional[List[int]] = Field(default=None)
    buffer_normal_dtype: Optional[str] = Field(default=None)
    buffer_confidence: Optional[str] = Field(default=None, description="Base64 confidence map")
    buffer_confidence_shape: Optional[List[int]] = Field(default=None)
    buffer_confidence_dtype: Optional[str] = Field(default=None)
    buffer_hole_mask: Optional[str] = Field(default=None, description="Base64 hole mask")
    buffer_hole_mask_shape: Optional[List[int]] = Field(default=None)
    buffer_hole_mask_dtype: Optional[str] = Field(default=None)
    buffer_hole_mask_compressed: Optional[bool] = Field(default=False, description="Whether hole_mask is zlib-compressed")


async def _ri3d_handler(request: RI3DRequest, mode: str) -> Dict:
    """Shared handler for RI3D repair and inpaint endpoints."""
    request_id = str(uuid.uuid4())[:8]
    start_time = time.time()

    logger.info(f"[{request_id}] RI3D {mode} request")

    try:
        m = get_loaded_ri3d_model()
    except Exception as e:
        raise AgentFriendlyError(
            status_code=503,
            code=ErrorCode.MODEL_NOT_LOADED,
            message=f"RI3D model failed to load: {e}",
            suggestion="Check service logs or redeploy.",
        )

    try:
        from io import BytesIO as _BytesIO
        import zlib as _zlib

        # Decode image (JPEG or raw bytes)
        img_bytes = base64.b64decode(request.image)
        if request.image_encoding == "jpeg":
            img_pil = Image.open(_BytesIO(img_bytes)).convert("RGB")
        else:
            img_arr = np.frombuffer(img_bytes, dtype=np.uint8).reshape(request.image_shape)
            img_pil = Image.fromarray(img_arr)

        # Build kwargs
        kwargs = {"mode": mode}
        if request.buffer_hole_mask:
            mask_data = base64.b64decode(request.buffer_hole_mask)
            if request.buffer_hole_mask_compressed:
                mask_data = _zlib.decompress(mask_data)
            kwargs["hole_mask"] = base64.b64encode(mask_data).decode("ascii")
            kwargs["hole_mask_shape"] = request.buffer_hole_mask_shape

        result = m.predict(img_pil, **kwargs)

        duration_ms = (time.time() - start_time) * 1000
        track_request(request_id, "success", duration_ms)
        logger.info(f"[{request_id}] RI3D {mode} complete: {duration_ms:.0f}ms")

        return result

    except Exception as e:
        duration_ms = (time.time() - start_time) * 1000
        error_msg = f"RI3D {mode} failed: {type(e).__name__}: {e}"
        logger.error(f"[{request_id}] {error_msg}")
        track_request(request_id, "failed", duration_ms, error_msg)
        raise AgentFriendlyError(
            status_code=500,
            code=ErrorCode.INFERENCE_FAILED,
            message=error_msg,
            suggestion="Check input data format and service logs.",
        )


@app.post("/ri3d/repair", tags=["RI3D"])
async def ri3d_repair(request: RI3DRequest, _api_key: str = Depends(verify_api_key)):
    """
    Repair a rendered image using RI3D.

    Cleans up rendering artifacts from splat-based rendering using
    conditioning buffers (depth, normals, confidence).

    **Request:** Base64-encoded image + conditioning buffers with shapes.
    **Response:** Base64-encoded repaired image + shape.
    """
    return await _ri3d_handler(request, mode="repair")


@app.post("/ri3d/inpaint", tags=["RI3D"])
async def ri3d_inpaint(request: RI3DRequest, _api_key: str = Depends(verify_api_key)):
    """
    Inpaint holes in a rendered image using RI3D.

    Fills disoccluded regions using the hole mask and conditioning context.

    **Request:** Base64-encoded image + hole_mask + conditioning buffers.
    **Response:** Base64-encoded completed image + shape.
    """
    return await _ri3d_handler(request, mode="inpaint")


# =============================================================================
# MVControl Multi-View Generation Endpoint
# =============================================================================

# Global MVControl model instance - loaded lazily
mvcontrol_model = None
mvcontrol_model_lock = threading.Lock()
mvcontrol_model_loading = False
mvcontrol_model_error = None


def get_loaded_mvcontrol_model():
    """Get the MVControl model, loading it if necessary (lazy loading)."""
    global mvcontrol_model, mvcontrol_model_loading, mvcontrol_model_error

    if mvcontrol_model is not None:
        return mvcontrol_model

    with mvcontrol_model_lock:
        if mvcontrol_model is not None:
            return mvcontrol_model

        logger.info("Loading MVControl model...")
        mvcontrol_model_loading = True
        mvcontrol_model_error = None
        try:
            from models.mvcontrol import MVControlModel
            m = MVControlModel()
            m.load()
            logger.info("MVControl model ready!")
            globals()['mvcontrol_model'] = m
            return m
        except Exception as e:
            mvcontrol_model_error = e
            logger.error(f"Failed to load MVControl model: {e}")
            raise
        finally:
            mvcontrol_model_loading = False


class MVControlViewInput(PydanticModel):
    """A single view for MVControl generation."""
    conditioning: str = Field(description="Base64-encoded conditioning image")
    conditioning_shape: List[int] = Field(description="Shape [H, W, 3]")
    depth: str = Field(description="Base64-encoded depth map")
    depth_shape: List[int] = Field(description="Shape [H, W]")
    normal: str = Field(description="Base64-encoded normal map")
    normal_shape: List[int] = Field(description="Shape [H, W, 3]")
    camera_pose: List[List[float]] = Field(description="4x4 camera matrix")


class MVControlRequest(PydanticModel):
    """Request for MVControl multi-view generation."""
    prompt: str = Field(default="", description="Text prompt for generation")
    guidance_scale: float = Field(default=7.5, description="Classifier-free guidance scale")
    num_steps: int = Field(default=50, description="Number of diffusion steps")
    num_views: int = Field(default=1, description="Number of views")
    views: List[MVControlViewInput] = Field(description="List of view inputs")


@app.post("/mvcontrol/generate", tags=["MVControl"])
async def mvcontrol_generate(request: MVControlRequest, _api_key: str = Depends(verify_api_key)):
    """
    Generate multi-view consistent images using MVControl.

    ControlNet-style conditioned generation for multi-view consistency.

    **Request:** List of views with conditioning images, depth, normals, camera poses.
    **Response:** List of generated images as base64.
    """
    request_id = str(uuid.uuid4())[:8]
    start_time = time.time()

    logger.info(f"[{request_id}] MVControl generate request: {len(request.views)} views")

    try:
        m = get_loaded_mvcontrol_model()
    except Exception as e:
        raise AgentFriendlyError(
            status_code=503,
            code=ErrorCode.MODEL_NOT_LOADED,
            message=f"MVControl model failed to load: {e}",
            suggestion="Check service logs or redeploy.",
        )

    try:
        # Decode views
        conditioning_images = []
        depth_maps = []
        normal_maps = []
        camera_poses = []

        for view in request.views:
            cond_bytes = base64.b64decode(view.conditioning)
            cond_arr = np.frombuffer(cond_bytes, dtype=np.uint8).reshape(view.conditioning_shape)
            conditioning_images.append(cond_arr)

            depth_bytes = base64.b64decode(view.depth)
            depth_arr = np.frombuffer(depth_bytes, dtype=np.float32).reshape(view.depth_shape)
            depth_maps.append(depth_arr)

            normal_bytes = base64.b64decode(view.normal)
            normal_arr = np.frombuffer(normal_bytes, dtype=np.float32).reshape(view.normal_shape)
            normal_maps.append(normal_arr)

            camera_poses.append(np.array(view.camera_pose, dtype=np.float32))

        # Build a dummy PIL image for the predict API (uses first conditioning image)
        img_pil = Image.fromarray(conditioning_images[0])

        result = m.predict(
            img_pil,
            conditioning_images=conditioning_images,
            depth_maps=depth_maps,
            normal_maps=normal_maps,
            camera_poses=camera_poses,
            prompt=request.prompt,
            guidance_scale=request.guidance_scale,
            num_steps=request.num_steps,
        )

        duration_ms = (time.time() - start_time) * 1000
        track_request(request_id, "success", duration_ms)
        logger.info(f"[{request_id}] MVControl generate complete: {duration_ms:.0f}ms")

        return result

    except Exception as e:
        duration_ms = (time.time() - start_time) * 1000
        error_msg = f"MVControl generate failed: {type(e).__name__}: {e}"
        logger.error(f"[{request_id}] {error_msg}")
        track_request(request_id, "failed", duration_ms, error_msg)
        raise AgentFriendlyError(
            status_code=500,
            code=ErrorCode.INFERENCE_FAILED,
            message=error_msg,
            suggestion="Check input data format and service logs.",
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)

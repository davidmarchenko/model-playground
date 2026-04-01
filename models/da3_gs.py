"""DA3 feed-forward 3DGS from multi-view images.

Uses DA3NESTED-GIANT-LARGE with infer_gs=True to predict gaussian splats
in a single forward pass — no iterative optimization needed.

Reference: https://github.com/ByteDance-Seed/Depth-Anything-3
"""

from __future__ import annotations

import logging
import sys
import time
from typing import List

import numpy as np

logger = logging.getLogger(__name__)

# Lazy-loaded model singleton
_model = None
_model_device = None


def _get_model():
    """Lazy-load DA3NESTED-GIANT-LARGE with 3DGS head."""
    global _model, _model_device
    if _model is not None:
        return _model

    import torch
    from depth_anything_3.api import DepthAnything3

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_id = "depth-anything/DA3NESTED-GIANT-LARGE"

    logger.info(f"Loading {model_id} on {device}...")
    start = time.time()

    _model = DepthAnything3.from_pretrained(model_id)
    _model = _model.to(device=device)
    _model_device = device

    elapsed = time.time() - start
    logger.info(f"DA3 GS model loaded in {elapsed:.1f}s on {device}")

    return _model


def predict_gs(
    images: List[np.ndarray],
    camtoworlds: List[np.ndarray],
    Ks: List[np.ndarray],
    max_gaussians: int = 200_000,
) -> bytes:
    """Predict gaussian splats from multi-view images via DA3 feed-forward.

    Args:
        images: List of (H, W, 3) uint8 RGB images.
        camtoworlds: List of (4, 4) float64 camera-to-world matrices.
        Ks: List of (3, 3) float64 intrinsic matrices.

    Returns:
        Binary PLY file bytes containing the gaussian splats.
    """
    model = _get_model()

    n_views = len(images)
    assert n_views == len(camtoworlds) == len(Ks), "Input count mismatch"
    assert n_views >= 1, f"Need at least 1 view, got {n_views}"

    logger.info(f"DA3 GS inference with {n_views} views, image size {images[0].shape[:2]}")

    # DA3 expects extrinsics as (N, 4, 4) camera-to-world matrices
    extrinsics = np.stack(camtoworlds, axis=0).astype(np.float64)  # (N, 4, 4)
    intrinsics = np.stack(Ks, axis=0)  # (N, 3, 3)

    import traceback
    import torch

    start = time.time()

    # Try with provided poses first; fall back to letting DA3 compute its own
    try:
        with torch.no_grad():
            prediction = model.inference(
                images,
                extrinsics=extrinsics,
                intrinsics=intrinsics,
                infer_gs=True,
                export_format="gs_ply",
            )
    except Exception as e:
        logger.warning(f"DA3 GS with provided poses failed: {e}")
        logger.warning(f"Traceback: {traceback.format_exc()}")
        logger.info("Retrying without extrinsics (DA3 will compute its own poses)...")
        with torch.no_grad():
            prediction = model.inference(
                images,
                infer_gs=True,
                export_format="gs_ply",
            )

    elapsed = time.time() - start
    logger.info(f"DA3 GS inference completed in {elapsed:.1f}s")

    # Extract gaussian data from prediction
    pred_attrs = [a for a in dir(prediction) if not a.startswith('_')]
    logger.info(f"DA3 prediction attributes: {pred_attrs}")

    gaussians = prediction.gaussians
    logger.info(f"Gaussians type: {type(gaussians)}")

    # If gaussians is already bytes (PLY), use directly
    if isinstance(gaussians, bytes):
        ply_bytes = gaussians
    elif isinstance(gaussians, str):
        # File path
        with open(gaussians, 'rb') as f:
            ply_bytes = f.read()
    elif hasattr(gaussians, 'read'):
        ply_bytes = gaussians.read()
    else:
        # gaussians is likely a structured object — try to export to PLY
        # Log its contents to understand the format
        if hasattr(gaussians, '__dict__'):
            g_attrs = {k: type(v).__name__ for k, v in gaussians.__dict__.items() if not k.startswith('_')}
            logger.info(f"Gaussians object attrs: {g_attrs}")
        elif isinstance(gaussians, dict):
            g_keys = {k: type(v).__name__ for k, v in gaussians.items()}
            logger.info(f"Gaussians dict keys: {g_keys}")

        # Try calling export methods if available
        if hasattr(gaussians, 'to_ply'):
            ply_bytes = gaussians.to_ply()
        elif hasattr(gaussians, 'export_ply'):
            ply_bytes = gaussians.export_ply()
        elif hasattr(gaussians, 'save'):
            import tempfile
            with tempfile.NamedTemporaryFile(suffix='.ply', delete=False) as tmp:
                tmp_path = tmp.name
            gaussians.save(tmp_path)
            with open(tmp_path, 'rb') as f:
                ply_bytes = f.read()
            import os
            os.unlink(tmp_path)
        else:
            # Last resort: try to build PLY from raw arrays
            ply_bytes = _gaussians_to_ply(gaussians, max_gaussians=max_gaussians)

    if isinstance(ply_bytes, (list, tuple)):
        ply_bytes = ply_bytes[0]

    logger.info(f"DA3 GS output: {len(ply_bytes):,} bytes PLY")

    return ply_bytes


def _gaussians_to_ply(gaussians, max_gaussians: int = 200_000) -> bytes:
    """Convert DA3 gaussian parameters to standard PLY format.

    Handles various formats: dict of tensors, named tuple, dataclass, etc.
    """
    import io
    import torch

    # Extract arrays from gaussians (try multiple access patterns)
    def _get(obj, *names):
        for name in names:
            if hasattr(obj, name):
                v = getattr(obj, name)
                if torch.is_tensor(v):
                    return v.detach().cpu().numpy()
                return np.asarray(v)
            if isinstance(obj, dict) and name in obj:
                v = obj[name]
                if torch.is_tensor(v):
                    return v.detach().cpu().numpy()
                return np.asarray(v)
        return None

    means = _get(gaussians, 'means', 'positions', 'xyz', 'pos', 'centers')
    scales = _get(gaussians, 'scales', 'scaling', 'log_scales')
    rotations = _get(gaussians, 'rotations', 'quats', 'quaternions', 'rot')
    opacities = _get(gaussians, 'opacities', 'opacity', 'alpha')
    colors = _get(gaussians, 'colors', 'harmonics', 'sh', 'shs', 'rgb', 'sh0')

    if means is None:
        logger.error(f"Cannot extract gaussians. Object type: {type(gaussians)}, "
                     f"dir: {[a for a in dir(gaussians) if not a.startswith('_')]}")
        raise RuntimeError(f"Cannot extract gaussian parameters from {type(gaussians)}")

    # Log shapes for debugging
    for name, arr in [("means", means), ("scales", scales), ("rotations", rotations),
                      ("opacities", opacities), ("colors", colors)]:
        if arr is not None:
            logger.info(f"  {name}: shape={arr.shape}, dtype={arr.dtype}")

    # ── Normalize all arrays to 2D (N, D) ──
    # Flatten batch dimension if present (B, N, D) -> (N, D)
    if means.ndim == 3:
        means = means.reshape(-1, means.shape[-1])
    N = means.shape[0]

    # Colors: handle SH harmonics — keep only DC band
    # DA3 outputs harmonics as (B, N, 3, K) where K=9 SH bands
    has_colors = colors is not None
    if has_colors:
        if colors.ndim == 4:
            colors = colors.reshape(-1, colors.shape[-2], colors.shape[-1])
        if colors.ndim == 3:
            if colors.shape[1] == 3 and colors.shape[2] != 3:
                colors = colors[:, :, 0]  # (N, 3, K) -> (N, 3)
                logger.info(f"  Extracted SH DC from (N,3,K): colors now {colors.shape}")
            elif colors.shape[2] == 3 and colors.shape[1] != 3:
                colors = colors[:, 0, :]  # (N, K, 3) -> (N, 3)
                logger.info(f"  Extracted SH DC from (N,K,3): colors now {colors.shape}")
            else:
                colors = colors.reshape(-1, colors.shape[-1])
        if colors.ndim == 2 and colors.shape[-1] >= 3:
            colors = colors[:, :3]
        else:
            has_colors = False

    has_opacity = opacities is not None
    if has_opacity:
        opacities = opacities.reshape(-1)[:N]

    has_scales = scales is not None
    if has_scales:
        if scales.ndim == 3:
            scales = scales.reshape(-1, scales.shape[-1])
        scales = scales[:N, :3]

    has_rotations = rotations is not None
    if has_rotations:
        if rotations.ndim == 3:
            rotations = rotations.reshape(-1, rotations.shape[-1])
        rotations = rotations[:N, :4]

    # ── Downsample if too many gaussians ──
    if max_gaussians and N > max_gaussians and has_opacity:
        top_idx = np.argsort(opacities)[-max_gaussians:]
        means = means[top_idx]
        if has_colors:
            colors = colors[top_idx]
        opacities = opacities[top_idx]
        if has_scales:
            scales = scales[top_idx]
        if has_rotations:
            rotations = rotations[top_idx]
        logger.info(f"Downsampled {N:,} -> {max_gaussians:,} gaussians (top by opacity)")
        N = max_gaussians

    # ── Convert to standard 3DGS PLY value spaces ──
    # DA3 outputs activated values; standard PLY viewers expect pre-activation:
    #   opacity: viewer applies sigmoid, so we store inverse_sigmoid(opacity)
    #   scales:  viewer applies exp, so we store log(scale)
    eps = 1e-6
    if has_opacity:
        # inverse sigmoid: logit(p) = log(p / (1 - p))
        opacities = np.clip(opacities, eps, 1.0 - eps)
        opacities = np.log(opacities / (1.0 - opacities))
        logger.info(f"  Converted opacity to logit space: range [{opacities.min():.2f}, {opacities.max():.2f}]")

    if has_scales:
        # log scale (viewer applies exp)
        scales = np.log(np.clip(scales, eps, None))
        logger.info(f"  Converted scales to log space: range [{scales.min():.2f}, {scales.max():.2f}]")

    logger.info(f"Building PLY from {N:,} gaussians")

    # ── Build PLY header ──
    header_lines = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {N}",
        "property float x",
        "property float y",
        "property float z",
    ]
    if has_colors:
        for i in range(3):
            header_lines.append(f"property float f_dc_{i}")
    if has_opacity:
        header_lines.append("property float opacity")
    if has_scales:
        for i in range(scales.shape[-1]):
            header_lines.append(f"property float scale_{i}")
    if has_rotations:
        for i in range(rotations.shape[-1]):
            header_lines.append(f"property float rot_{i}")

    header_lines.append("end_header")
    header = "\n".join(header_lines) + "\n"

    # Build interleaved vertex data using numpy (vectorized, no per-element loop)
    # Collect all columns as float32 arrays, then hstack and write at once
    columns = [means[:, :3].astype(np.float32)]
    if has_colors:
        columns.append(colors[:, :3].astype(np.float32))
    if has_opacity:
        columns.append(opacities.reshape(-1, 1).astype(np.float32))
    if has_scales:
        columns.append(scales[:, :3].astype(np.float32))
    if has_rotations:
        columns.append(rotations[:, :4].astype(np.float32))

    vertex_data = np.hstack(columns)  # (N, total_floats)
    # Ensure little-endian byte order
    if vertex_data.dtype.byteorder not in ('<', '=') or (
        vertex_data.dtype.byteorder == '=' and sys.byteorder != 'little'
    ):
        vertex_data = vertex_data.astype(vertex_data.dtype.newbyteorder('<'))

    buf = io.BytesIO()
    buf.write(header.encode("ascii"))
    buf.write(vertex_data.tobytes())

    return buf.getvalue()


def warmup():
    """Pre-load the model to avoid cold start latency."""
    _get_model()
    logger.info("DA3 GS model warmed up")

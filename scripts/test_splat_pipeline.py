#!/usr/bin/env python3
"""
Smoke test for the Image → Depth → 3DGS pipeline.

Usage:
  # With a running server (uses /predict for depth, then /splat for PLY):
  python scripts/test_splat_pipeline.py --image path/to/image.png --server http://localhost:8080

  # Without a server (generates a synthetic depth map, tests PLY export only):
  python scripts/test_splat_pipeline.py --image path/to/image.png --offline

  # No image at all (fully synthetic test):
  python scripts/test_splat_pipeline.py --offline
"""

import argparse
import base64
import json
import struct
import sys
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image


def image_to_b64(img: Image.Image, fmt="PNG") -> str:
    buf = BytesIO()
    img.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def b64_to_image(b64: str) -> Image.Image:
    return Image.open(BytesIO(base64.b64decode(b64)))


def make_synthetic_depth(img: Image.Image) -> Image.Image:
    """Create a simple gradient depth map matching the image size."""
    w, h = img.size
    # Vertical gradient: closer at bottom, farther at top
    arr = np.tile(
        np.linspace(40, 220, h, dtype=np.uint8).reshape(-1, 1),
        (1, w),
    )
    return Image.fromarray(arr, mode="L")


def validate_ply(ply_bytes: bytes) -> dict:
    """Parse and validate a PLY file, return summary info."""
    header_end = ply_bytes.index(b"end_header\n") + len(b"end_header\n")
    header = ply_bytes[:header_end].decode("ascii")
    binary = ply_bytes[header_end:]

    # Extract vertex count from header
    for line in header.split("\n"):
        if line.startswith("element vertex"):
            n_points = int(line.split()[-1])
            break
    else:
        raise ValueError("No 'element vertex' in PLY header")

    expected_bytes = n_points * 17 * 4
    if len(binary) != expected_bytes:
        raise ValueError(
            f"Binary size mismatch: got {len(binary)}, expected {expected_bytes} "
            f"({n_points} points × 17 floats × 4 bytes)"
        )

    # Parse first few points to check for NaN/Inf
    n_check = min(n_points, 100)
    for i in range(n_check):
        offset = i * 17 * 4
        vals = struct.unpack("<17f", binary[offset:offset + 68])
        for j, v in enumerate(vals):
            if not np.isfinite(v):
                raise ValueError(f"Non-finite value at point {i}, field {j}: {v}")

    # Compute bounding box from all points
    if n_points > 0:
        all_xyz = np.frombuffer(binary, dtype="<f4").reshape(n_points, 17)[:, :3]
        bbox_min = all_xyz.min(axis=0)
        bbox_max = all_xyz.max(axis=0)
    else:
        bbox_min = bbox_max = np.zeros(3)

    return {
        "n_points": n_points,
        "file_size_bytes": len(ply_bytes),
        "bbox_min": bbox_min.tolist(),
        "bbox_max": bbox_max.tolist(),
        "has_17_properties": header.count("property float") == 17,
    }


def test_offline(image_path: str = None, output_path: str = None):
    """Test the pipeline without a server, using local imports."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

    # Mock torch if not installed (depth_splat doesn't need it for fallback)
    try:
        import torch  # noqa: F401
    except ImportError:
        from unittest.mock import MagicMock
        sys.modules["torch"] = MagicMock()
        sys.modules["torch.nn"] = MagicMock()
        sys.modules["torch.nn.functional"] = MagicMock()
        # Also mock depth_anything_3 which models/__init__.py tries to import
        sys.modules["models.depth_anything_3"] = MagicMock()

    from models.depth_splat import DepthSplatWrapper, export_ply, generate_camera_poses

    # Load or generate image
    if image_path:
        print(f"Loading image: {image_path}")
        img = Image.open(image_path).convert("RGB")
    else:
        print("No image provided, generating 128x128 synthetic test image")
        arr = np.random.randint(50, 200, (128, 128, 3), dtype=np.uint8)
        img = Image.fromarray(arr)

    w, h = img.size
    print(f"Image size: {w}x{h}")

    # Generate synthetic depth
    depth_img = make_synthetic_depth(img)
    print(f"Generated synthetic depth map: {depth_img.size}")

    # Convert to arrays
    image_arr = np.array(img)
    depth_arr = np.array(depth_img, dtype=np.float32) / 255.0

    # Generate camera poses
    intrinsics, extrinsics = generate_camera_poses(
        grid_rows=1, grid_cols=1, tile_size=w, tile_height=h, camera_angle_deg=35.0,
    )
    print(f"Intrinsics:\n{intrinsics}")
    print(f"Extrinsics:\n{extrinsics}")

    # Run fallback generator
    wrapper = DepthSplatWrapper()
    # Don't call load() — uses depth-based fallback (no GPU needed)
    print("Running depth-based Gaussian splat generation (fallback, no GPU)...")
    gaussians = wrapper.generate_splat(image_arr, depth_arr, intrinsics, extrinsics)

    print(f"Generated {gaussians['means'].shape[0]} Gaussian points")
    print(f"  means range:     [{gaussians['means'].min():.2f}, {gaussians['means'].max():.2f}]")
    print(f"  colors range:    [{gaussians['colors'].min():.2f}, {gaussians['colors'].max():.2f}]")
    print(f"  opacities range: [{gaussians['opacities'].min():.2f}, {gaussians['opacities'].max():.2f}]")
    print(f"  scales range:    [{gaussians['scales'].min():.2f}, {gaussians['scales'].max():.2f}]")

    # Export to PLY
    ply_bytes = export_ply(**gaussians)
    info = validate_ply(ply_bytes)
    print(f"\nPLY validation: OK")
    print(f"  Points:    {info['n_points']}")
    print(f"  File size: {info['file_size_bytes']:,} bytes")
    print(f"  BBox min:  {[f'{v:.2f}' for v in info['bbox_min']]}")
    print(f"  BBox max:  {[f'{v:.2f}' for v in info['bbox_max']]}")
    print(f"  17 props:  {info['has_17_properties']}")

    # Save PLY
    out = output_path or "test_output.ply"
    Path(out).write_bytes(ply_bytes)
    print(f"\nSaved PLY to: {out}")
    print("SUCCESS — open in a 3DGS viewer to inspect visually.")


def test_with_server(image_path: str, server_url: str, output_path: str = None):
    """Test the full pipeline via the running server."""
    import requests

    server_url = server_url.rstrip("/")

    # Check health
    print(f"Checking server health at {server_url}/health ...")
    resp = requests.get(f"{server_url}/health")
    resp.raise_for_status()
    health = resp.json()
    print(f"  Status: {health['status']}")
    print(f"  Depth model: {health.get('model_status', 'unknown')}")
    print(f"  Splat model: {health.get('splat_model_status', 'unknown')}")

    # Load image
    if image_path:
        print(f"\nLoading image: {image_path}")
        img = Image.open(image_path).convert("RGB")
    else:
        print("\nNo image provided, generating synthetic test image")
        arr = np.random.randint(50, 200, (256, 256, 3), dtype=np.uint8)
        img = Image.fromarray(arr)

    w, h = img.size
    print(f"Image size: {w}x{h}")

    # Step 1: Get depth map via /predict
    print("\nStep 1: Generating depth map via /predict ...")
    img_b64 = image_to_b64(img)
    resp = requests.post(f"{server_url}/predict", json={"image": img_b64})
    if resp.status_code != 200:
        print(f"  /predict failed ({resp.status_code}): {resp.text[:200]}")
        print("  Falling back to synthetic depth map")
        depth_img = make_synthetic_depth(img)
    else:
        pred = resp.json()
        depth_img = b64_to_image(pred["depth_map"])
        print(f"  Depth map received: {depth_img.size}")
        print(f"  Depth range: [{pred.get('depth_min', '?')}, {pred.get('depth_max', '?')}]")

    # Ensure depth matches image size
    if depth_img.size != img.size:
        depth_img = depth_img.resize(img.size, Image.BILINEAR)

    depth_b64 = image_to_b64(depth_img.convert("L"))

    # Step 2: Generate splat via /splat
    print("\nStep 2: Generating Gaussian splat via /splat ...")
    resp = requests.post(f"{server_url}/splat", json={
        "tiles": [{"data": img_b64, "depth": depth_b64, "row": 0, "col": 0}],
        "camera_angle": 35.0,
    })

    if resp.status_code != 200:
        print(f"  /splat failed ({resp.status_code}):")
        try:
            err = resp.json()
            print(f"  Code: {err.get('code')}")
            print(f"  Message: {err.get('message')}")
            print(f"  Suggestion: {err.get('suggestion')}")
        except Exception:
            print(f"  {resp.text[:300]}")
        sys.exit(1)

    result = resp.json()
    print(f"  Points: {result['point_count']}")
    print(f"  Format: {result['format']}")
    print(f"  Time:   {result['generation_time_ms']:.0f}ms")

    # Validate PLY
    ply_bytes = base64.b64decode(result["splat_ply"])
    info = validate_ply(ply_bytes)
    print(f"\nPLY validation: OK")
    print(f"  File size: {info['file_size_bytes']:,} bytes")
    print(f"  BBox min:  {[f'{v:.2f}' for v in info['bbox_min']]}")
    print(f"  BBox max:  {[f'{v:.2f}' for v in info['bbox_max']]}")

    # Save
    out = output_path or "test_output.ply"
    Path(out).write_bytes(ply_bytes)
    print(f"\nSaved PLY to: {out}")
    print("SUCCESS — open in a 3DGS viewer (e.g. https://antimatter15.com/splat/) to inspect.")


def main():
    parser = argparse.ArgumentParser(description="Test the Image → 3DGS pipeline")
    parser.add_argument("--image", help="Path to input image (optional, generates synthetic if omitted)")
    parser.add_argument("--server", help="Server URL (e.g. http://localhost:8080)")
    parser.add_argument("--offline", action="store_true", help="Test without a server (local fallback only)")
    parser.add_argument("--output", "-o", help="Output PLY path (default: test_output.ply)")
    args = parser.parse_args()

    if not args.server and not args.offline:
        print("Specify --server URL or --offline. Use --help for details.")
        sys.exit(1)

    if args.offline:
        test_offline(args.image, args.output)
    else:
        test_with_server(args.image, args.server, args.output)


if __name__ == "__main__":
    main()

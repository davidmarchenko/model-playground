#!/usr/bin/env python3
"""
Image → Gaussian Splat PLY

    # Offline (no server, no GPU — synthetic depth, fast but flat geometry)
    python examples/image_to_splat.py photo.jpg

    # With server (real depth from DA3MONO → proper 3D)
    python examples/image_to_splat.py photo.jpg --server http://localhost:8080

    # Large images get auto-tiled (with overlap blending + global normalization)
    python examples/image_to_splat.py 8k_image.jpg --server http://localhost:8080 --tile-size 1024

    # From a URL
    python examples/image_to_splat.py https://picsum.photos/512/512 --server http://localhost:8080

View the result: drop the .ply into https://antimatter15.com/splat/

Requirements: pip install pillow numpy requests
"""

import argparse
import base64
import math
import sys
import time
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image


def load_image(source: str) -> Image.Image:
    """Load an image from a URL or local file path."""
    if source.startswith(("http://", "https://")):
        import requests
        print(f"Downloading {source} ...")
        resp = requests.get(source, timeout=30)
        resp.raise_for_status()
        return Image.open(BytesIO(resp.content)).convert("RGB")
    else:
        return Image.open(source).convert("RGB")


def image_to_b64(img: Image.Image, fmt: str = "PNG") -> str:
    buf = BytesIO()
    img.save(buf, format=fmt, **({"quality": 90} if fmt == "JPEG" else {}))
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def slice_into_tiles(img: Image.Image, tile_size: int, overlap: int):
    """
    Slice a large image into overlapping tiles.

    Returns:
        tiles: list of (row, col, PIL.Image) tuples
        grid_rows, grid_cols: grid dimensions
        effective_step: pixels between tile origins
    """
    w, h = img.size
    step = tile_size - overlap  # how far to move between tile origins

    # Calculate grid dimensions
    grid_cols = max(1, math.ceil((w - overlap) / step))
    grid_rows = max(1, math.ceil((h - overlap) / step))

    tiles = []
    for r in range(grid_rows):
        for c in range(grid_cols):
            x0 = min(c * step, w - tile_size)
            y0 = min(r * step, h - tile_size)
            x0 = max(0, x0)
            y0 = max(0, y0)
            x1 = min(x0 + tile_size, w)
            y1 = min(y0 + tile_size, h)

            tile = img.crop((x0, y0, x1, y1))
            tiles.append((r, c, tile))

    return tiles, grid_rows, grid_cols


def run_with_server(img: Image.Image, server: str, angle: float, output: str,
                    tile_size: int, overlap: int):
    """Full pipeline: /stitch for tiled depth, then /splat for 3D."""
    import requests as req

    w, h = img.size
    needs_tiling = w > tile_size or h > tile_size

    # Health check
    print(f"Server: {server}")
    try:
        health = req.get(f"{server}/health", timeout=120).json()
        print(f"  Depth model: {health.get('model_status', '?')}")
        print(f"  Splat model: {health.get('splat_model_status', '?')}")
    except (req.ConnectionError, req.Timeout):
        print(f"  Cannot connect to {server} (cold start may take a while)")
        print(f"  Try again in a minute, or start a local server with: python server.py")
        sys.exit(1)

    if needs_tiling:
        rgb_b64, depth_b64 = _stitch_tiled(img, server, tile_size, overlap, req)
    else:
        rgb_b64, depth_b64 = _predict_single_depth(img, server, req)

    # Generate splat via /splat
    print(f"\nStep 2/2: Generating Gaussian splat via /splat ...")
    t0 = time.time()
    resp = req.post(
        f"{server}/splat",
        json={
            "tiles": [{
                "data": rgb_b64,
                "depth": depth_b64,
                "row": 0,
                "col": 0,
            }],
            "camera_angle": angle,
        },
        timeout=300,
    )
    if resp.status_code != 200:
        _print_error(resp)
        sys.exit(1)

    result = resp.json()
    print(f"  {result['point_count']:,} points in {time.time() - t0:.1f}s")

    ply_bytes = base64.b64decode(result["splat_ply"])
    Path(output).write_bytes(ply_bytes)
    print(f"\nSaved: {output} ({len(ply_bytes):,} bytes)")
    print(f"View:  https://antimatter15.com/splat/")


def _predict_single_depth(img, server, req):
    """Get depth for a single small image via /predict. Returns numpy array 0-1."""
    w, h = img.size
    img_b64 = image_to_b64(img, fmt="JPEG")

    print(f"\nStep 1/2: Depth estimation via /predict ({w}x{h}) ...")
    t0 = time.time()
    resp = req.post(
        f"{server}/predict",
        json={"image_url": f"data:image/jpeg;base64,{img_b64}"},
        timeout=180,
    )
    if resp.status_code != 200:
        _print_error(resp)
        sys.exit(1)

    result = resp.json()
    depth_b64 = result.get("result", result).get("depth_map")
    if not depth_b64:
        print("  ERROR: no depth_map in response")
        sys.exit(1)

    print(f"  Done in {time.time() - t0:.1f}s")

    depth_img = Image.open(BytesIO(base64.b64decode(depth_b64))).convert("L")
    if depth_img.size != (w, h):
        depth_img = depth_img.resize((w, h), Image.BILINEAR)

    return image_to_b64(img, fmt="JPEG"), image_to_b64(depth_img)


def _stitch_tiled(img, server, tile_size, overlap, req):
    """Slice into tiles, predict depth per-tile, stitch client-side."""
    w, h = img.size

    tiles, grid_rows, grid_cols = slice_into_tiles(img, tile_size, overlap)
    n_tiles = len(tiles)
    step = tile_size - overlap

    print(f"\nStep 1/2: Tiled depth estimation (per-tile /predict)")
    print(f"  Image {w}x{h} → {grid_cols}x{grid_rows} grid of {tile_size}x{tile_size} tiles ({n_tiles} total)")
    print(f"  Overlap: {overlap}px")

    # Predict depth for each tile individually
    t0 = time.time()
    tile_depths = {}
    for i, (r, c, tile_img) in enumerate(tiles):
        tw, th = tile_img.size
        tile_b64 = image_to_b64(tile_img, fmt="JPEG")
        print(f"  Tile {i+1}/{n_tiles} (row={r}, col={c}, {tw}x{th}) ...", end=" ", flush=True)

        resp = req.post(
            f"{server}/predict",
            json={"image_url": f"data:image/jpeg;base64,{tile_b64}"},
            timeout=180,
        )
        if resp.status_code != 200:
            print("FAILED")
            _print_error(resp)
            sys.exit(1)

        result = resp.json()
        depth_b64 = result.get("result", result).get("depth_map")
        if not depth_b64:
            print("ERROR: no depth_map")
            sys.exit(1)

        depth_tile = Image.open(BytesIO(base64.b64decode(depth_b64))).convert("L")
        if depth_tile.size != (tw, th):
            depth_tile = depth_tile.resize((tw, th), Image.BILINEAR)
        tile_depths[(r, c)] = np.array(depth_tile, dtype=np.float32)
        print("done")

    elapsed = time.time() - t0
    print(f"  All tiles done in {elapsed:.1f}s")

    # Global normalization: find min/max across all tiles
    all_min = min(d.min() for d in tile_depths.values())
    all_max = max(d.max() for d in tile_depths.values())
    depth_range = all_max - all_min if all_max > all_min else 1.0

    # Stitch into full image with overlap blending
    stitched_depth = np.zeros((h, w), dtype=np.float32)
    stitched_weight = np.zeros((h, w), dtype=np.float32)

    for (r, c), depth_arr in tile_depths.items():
        th, tw = depth_arr.shape
        x0 = min(c * step, w - tile_size)
        y0 = min(r * step, h - tile_size)
        x0 = max(0, x0)
        y0 = max(0, y0)

        # Normalize to 0-255 using global range
        norm = ((depth_arr - all_min) / depth_range * 255.0).clip(0, 255)

        # Create blend weight (feather edges in overlap regions)
        weight = np.ones_like(norm)
        if overlap > 0:
            for edge in range(overlap):
                fade = (edge + 1) / overlap
                if r > 0:
                    weight[edge, :] *= fade
                if r < grid_rows - 1:
                    weight[-(edge + 1), :] *= fade
                if c > 0:
                    weight[:, edge] *= fade
                if c < grid_cols - 1:
                    weight[:, -(edge + 1)] *= fade

        stitched_depth[y0:y0+th, x0:x0+tw] += norm * weight
        stitched_weight[y0:y0+th, x0:x0+tw] += weight

    # Normalize by accumulated weights
    mask = stitched_weight > 0
    stitched_depth[mask] /= stitched_weight[mask]

    depth_img = Image.fromarray(stitched_depth.clip(0, 255).astype(np.uint8), mode="L")

    print(f"  Stitched size: {w}x{h}")
    print(f"  Depth range: {all_min:.1f} – {all_max:.1f}")

    depth_img = Image.fromarray(stitched_depth.clip(0, 255).astype(np.uint8), mode="L")
    return image_to_b64(img), image_to_b64(depth_img)


def _depth_to_gaussians(image: np.ndarray, depth: np.ndarray, angle: float) -> dict:
    """
    Convert image + depth map into Gaussian splat parameters.

    Creates a front-facing point cloud where:
    - X, Y are pixel positions (centered, normalized)
    - Z comes from the depth map
    - Camera is positioned above looking down at `angle` degrees
    """
    h, w = image.shape[:2]

    # Subsample large images to ~100k points
    max_points = 100_000
    total_pixels = h * w
    step = max(1, int(np.sqrt(total_pixels / max_points)))

    ys = np.arange(0, h, step)
    xs = np.arange(0, w, step)
    yy, xx = np.meshgrid(ys, xs, indexing='ij')
    yy = yy.flatten()
    xx = xx.flatten()

    # Get depth and filter near-zero
    d = depth[yy, xx].astype(np.float32)
    valid = d > 0.01
    yy, xx, d = yy[valid], xx[valid], d[valid]
    n_points = len(yy)

    if n_points == 0:
        return {
            "means": np.zeros((1, 3), dtype=np.float32),
            "colors": np.zeros((1, 3), dtype=np.float32),
            "opacities": np.ones((1,), dtype=np.float32),
            "scales": np.ones((1, 3), dtype=np.float32) * -5.0,
            "rotations": np.array([[1, 0, 0, 0]], dtype=np.float32),
        }

    # Normalize positions to [-1, 1] range
    scene_scale = max(w, h) / 2.0
    x_norm = (xx.astype(np.float32) - w / 2.0) / scene_scale
    y_norm = (yy.astype(np.float32) - h / 2.0) / scene_scale

    # Depth as Z displacement (invert so closer = higher Z)
    z_norm = (1.0 - d) * 0.3

    means = np.stack([x_norm, y_norm, z_norm], axis=-1)

    # Colors → SH DC coefficients (what splat viewers expect)
    SH_C0 = 0.2820947917738781
    rgb = image[yy, xx].astype(np.float32) / 255.0
    colors = (rgb - 0.5) / SH_C0

    # Opacities (logit space — higher value = more opaque)
    opacities = np.full(n_points, 5.0, dtype=np.float32)

    # Scales (log space) — each splat should be a small disc covering ~1 pixel
    # Use 1.2x step to ensure slight overlap for dense coverage
    point_spacing = 1.2 * step / scene_scale
    log_scale_xy = np.log(max(point_spacing, 1e-6))
    scales = np.full((n_points, 3), log_scale_xy, dtype=np.float32)
    # Very thin in Z so splats are flat discs
    scales[:, 2] = log_scale_xy - 4.0

    # Identity rotations
    rotations = np.zeros((n_points, 4), dtype=np.float32)
    rotations[:, 0] = 1.0

    return {
        "means": means,
        "colors": colors,
        "opacities": opacities,
        "scales": scales,
        "rotations": rotations,
    }


def _print_error(resp):
    """Print a structured error from a failed response."""
    try:
        err = resp.json()
        print(f"  ERROR ({resp.status_code}): {err.get('message', resp.text[:300])}")
        if err.get("suggestion"):
            print(f"  Suggestion: {err['suggestion']}")
    except Exception:
        print(f"  ERROR ({resp.status_code}): {resp.text[:300]}")


def run_offline(img: Image.Image, angle: float, output: str):
    """Offline fallback: synthetic depth, no GPU needed."""
    w, h = img.size

    print("Generating synthetic depth map ...")
    depth = np.tile(
        np.linspace(0.15, 0.95, h, dtype=np.float32).reshape(-1, 1),
        (1, w),
    )

    print("Generating Gaussian splat (offline fallback) ...")
    t0 = time.time()
    gaussians = _depth_to_gaussians(np.array(img), depth, angle)
    elapsed = time.time() - t0

    print(f"  {gaussians['means'].shape[0]:,} points in {elapsed:.1f}s")

    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    try:
        import torch  # noqa: F401
    except ImportError:
        from unittest.mock import MagicMock
        sys.modules["torch"] = MagicMock()
        sys.modules["torch.nn"] = MagicMock()
        sys.modules["torch.nn.functional"] = MagicMock()
        sys.modules.setdefault("models.depth_anything_3", MagicMock())

    from models.depth_splat import export_ply

    ply_bytes = export_ply(**gaussians)
    Path(output).write_bytes(ply_bytes)
    print(f"\nSaved: {output} ({len(ply_bytes):,} bytes)")
    print(f"View:  https://antimatter15.com/splat/")
    print(f"\nNote: offline mode uses synthetic depth (flat geometry).")
    print(f"      Use --server URL for real 3D from DA3MONO depth estimation.")


def main():
    parser = argparse.ArgumentParser(
        description="Image → Gaussian Splat PLY",
        epilog="Examples:\n"
               "  python examples/image_to_splat.py photo.jpg\n"
               "  python examples/image_to_splat.py photo.jpg --server http://localhost:8080\n"
               "  python examples/image_to_splat.py 8k.jpg --server http://localhost:8080 --tile-size 1024\n"
               "  python examples/image_to_splat.py https://picsum.photos/512/512 -o scene.ply\n",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("image", help="Image URL or local file path")
    parser.add_argument("-o", "--output", default="output.ply",
                        help="Output .ply path (default: output.ply)")
    parser.add_argument("--angle", type=float, default=35.0,
                        help="Camera angle 5-90 degrees (default: 35)")
    parser.add_argument("--server",
                        help="Server URL for full pipeline (e.g. http://localhost:8080). "
                             "Without this, runs offline with synthetic depth.")
    parser.add_argument("--tile-size", type=int, default=1024,
                        help="Max tile size in pixels for large images (default: 1024). "
                             "Images larger than this are auto-tiled with overlap blending.")
    parser.add_argument("--overlap", type=int, default=64,
                        help="Overlap in pixels between adjacent tiles for blending (default: 64)")
    args = parser.parse_args()

    if not 5 <= args.angle <= 90:
        print(f"Error: angle must be 5–90, got {args.angle}")
        sys.exit(1)

    if args.tile_size < 128:
        print(f"Error: tile-size must be at least 128, got {args.tile_size}")
        sys.exit(1)

    if args.overlap < 0 or args.overlap >= args.tile_size // 2:
        print(f"Error: overlap must be 0–{args.tile_size // 2 - 1}, got {args.overlap}")
        sys.exit(1)

    img = load_image(args.image)
    w, h = img.size
    print(f"Image: {w}x{h}")

    if args.server:
        run_with_server(img, args.server.rstrip("/"), args.angle, args.output,
                        args.tile_size, args.overlap)
    else:
        run_offline(img, args.angle, args.output)


if __name__ == "__main__":
    main()

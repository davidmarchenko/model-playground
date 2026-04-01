# Model Playground: `/splat` Endpoint

Generate Gaussian Splat `.ply` files from tile images + depth maps. Converts 2D images into 3D point clouds viewable in any Gaussian Splatting viewer.

## Quick Start (No Server)

```bash
# From any directory — just pass an image URL or file path
python examples/image_to_splat.py https://picsum.photos/512/512
python examples/image_to_splat.py photo.jpg -o scene.ply --angle 60

# View: drop output.ply into https://antimatter15.com/splat/
```

This uses the depth-based fallback path (no GPU, no server, no DepthSplat install needed).

## Endpoint

### `POST /splat`

**Request:**
```json
{
  "tiles": [
    {
      "data": "<base64 RGB PNG/JPG>",
      "depth": "<base64 grayscale depth PNG>",
      "row": 0,
      "col": 0
    }
  ],
  "camera_angle": 35,
  "output_format": "ply"
}
```

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `tiles` | array | Yes | — | Tile images with their depth maps |
| `tiles[].data` | string | Yes | — | Base64-encoded RGB tile image (PNG or JPG) |
| `tiles[].depth` | string | Yes | — | Base64-encoded depth map (grayscale PNG, same size as data) |
| `tiles[].row` | int | Yes | — | Row position (0-indexed) |
| `tiles[].col` | int | Yes | — | Column position (0-indexed) |
| `camera_angle` | float | No | 35 | Camera elevation angle in degrees (5–90) |
| `output_format` | string | No | "ply" | Output format (only "ply" supported) |

**Constraints:**
- Maximum 25 tiles (5×5 grid)
- All tiles must be the same size
- Depth tiles must match their RGB tile dimensions
- Tiles must form a complete rectangular grid (no gaps)
- `camera_angle` must be between 5 and 90 degrees

**Response (200):**
```json
{
  "splat_ply": "<base64-encoded binary PLY>",
  "point_count": 65536,
  "format": "ply",
  "generation_time_ms": 450.23
}
```

**Error Response (4xx/5xx):**
```json
{
  "error": true,
  "code": "INVALID_PARAMETERS",
  "message": "Incomplete grid: missing tiles at [(1, 0)]",
  "suggestion": "Ensure all grid positions are filled."
}
```

## Pipeline

```
Image + Depth ──→ Stitch tiles ──→ Camera poses ──→ Generate Gaussians ──→ PLY
                  (if multi-tile)   (from grid       (DepthSplat or
                                     dimensions)      depth fallback)
```

1. **Validate** tiles (sizes match, grid complete, no duplicates)
2. **Stitch** tiles into a single image + depth map (no overlap)
3. **Generate camera poses** from grid dimensions and `camera_angle`
4. **Generate Gaussians** — uses DepthSplat if installed, otherwise falls back to depth-based back-projection
5. **Export** to binary PLY format (17 floats per point)
6. **Base64-encode** and return

### Fallback Path (No GPU)

When DepthSplat is not installed, the endpoint uses a depth-based fallback that:
- Back-projects pixels into 3D using the depth map and camera intrinsics
- Subsamples large images to ~100k points max
- Assigns identity rotations and uniform scales/opacities
- Filters out zero/near-zero depth values

This produces a colored point cloud that approximates a Gaussian splat. It runs on CPU and requires no model weights.

### Camera Pose Generation

For a tile grid of size `(rows, cols)` with tile dimensions `(w, h)`:
- **Intrinsics**: Normalized 3×3 matrix assuming ~60° horizontal FOV, principal point at image center
- **Extrinsics**: 4×4 camera-to-world matrix (OpenCV convention) with camera pitched down by `camera_angle` degrees
- Camera distance scales with scene size (1.5× the larger dimension)
- Minimum angle clamped to 5° to avoid degenerate side-on poses

## PLY Format

Standard Gaussian Splatting binary PLY (compatible with gsplat.js, SIBR viewer, antimatter15/splat):

```
ply
format binary_little_endian 1.0
element vertex N
property float x          # position
property float y
property float z
property float nx         # normals (zeros)
property float ny
property float nz
property float f_dc_0     # RGB color (SH DC component)
property float f_dc_1
property float f_dc_2
property float opacity     # opacity (logit space)
property float scale_0     # scale (log space)
property float scale_1
property float scale_2
property float rot_0       # rotation quaternion (wxyz)
property float rot_1
property float rot_2
property float rot_3
end_header
<binary little-endian float32 data, 68 bytes per point>
```

## Health Check

`GET /health` includes splat model status:

```json
{
  "status": "healthy",
  "model_name": "depth-anything-v2",
  "model_status": "loaded",
  "splat_model_name": "depthsplat",
  "splat_model_status": "loaded",
  "gpu_type": "nvidia-l4",
  "cost_per_hour": "$0.70"
}
```

Possible `splat_model_status` values: `not_loaded`, `loading`, `loaded`, `error: <message>`

The splat model is loaded lazily on the first `/splat` request. Failed loads are retried on subsequent requests (errors are not cached permanently).

## Testing

```bash
# Unit tests (87 tests, no GPU needed)
pytest tests/test_splat_endpoint.py -v

# Offline smoke test (no server)
python scripts/test_splat_pipeline.py --offline
python scripts/test_splat_pipeline.py --offline --image photo.png

# Quick example (no server)
python examples/image_to_splat.py https://picsum.photos/256/256

# With running server
python scripts/test_splat_pipeline.py --server http://localhost:8080 --image photo.png
```

## Integration with World Builder

The World Builder calls this endpoint via `ModelPlaygroundService.generateSplat()`:
1. After depth estimation, user requests 3D view
2. World Builder sends tile images + per-tile depth maps to `/splat`
3. Response PLY is stored in agent state and served to the frontend
4. Frontend loads PLY in gsplat.js viewer

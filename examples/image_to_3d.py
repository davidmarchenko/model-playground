#!/usr/bin/env python3
"""
Image → 3D Parallax Viewer (Three.js)

    # With server (real depth from DA3MONO)
    python examples/image_to_3d.py photo.jpg --server http://localhost:8080

    # Offline (synthetic depth, flat — just for testing the viewer)
    python examples/image_to_3d.py photo.jpg

    # Large images get auto-tiled
    python examples/image_to_3d.py 8k.jpg --server http://localhost:8080 --tile-size 1024

Opens the result in your browser automatically.

Requirements: pip install pillow numpy requests
"""

import argparse
import base64
import math
import os
import sys
import tempfile
import time
import webbrowser
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image


def load_image(source: str) -> Image.Image:
    if source.startswith(("http://", "https://")):
        import requests
        print(f"Downloading {source} ...")
        resp = requests.get(source, timeout=30)
        resp.raise_for_status()
        return Image.open(BytesIO(resp.content)).convert("RGB")
    return Image.open(source).convert("RGB")


def image_to_b64(img: Image.Image, fmt: str = "PNG") -> str:
    buf = BytesIO()
    img.save(buf, format=fmt, **({"quality": 90} if fmt == "JPEG" else {}))
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def image_to_data_uri(img: Image.Image, fmt: str = "JPEG") -> str:
    b64 = image_to_b64(img, fmt=fmt)
    mime = "image/jpeg" if fmt == "JPEG" else "image/png"
    return f"data:{mime};base64,{b64}"


def slice_into_tiles(img: Image.Image, tile_size: int, overlap: int):
    w, h = img.size
    step = tile_size - overlap
    grid_cols = max(1, math.ceil((w - overlap) / step))
    grid_rows = max(1, math.ceil((h - overlap) / step))
    tiles = []
    for r in range(grid_rows):
        for c in range(grid_cols):
            x0 = max(0, min(c * step, w - tile_size))
            y0 = max(0, min(r * step, h - tile_size))
            x1 = min(x0 + tile_size, w)
            y1 = min(y0 + tile_size, h)
            tiles.append((r, c, img.crop((x0, y0, x1, y1))))
    return tiles, grid_rows, grid_cols


def get_depth_from_server(img, server, tile_size, overlap, downsample=0):
    import requests as req

    w, h = img.size

    print(f"Server: {server}")
    try:
        health = req.get(f"{server}/health", timeout=120).json()
        print(f"  Depth model: {health.get('model_status', '?')}")
    except (req.ConnectionError, req.Timeout):
        print(f"  Cannot connect to {server}")
        sys.exit(1)

    # Downsample: send a smaller image for globally-consistent depth,
    # then upscale the depth map back to original size
    if downsample > 0 and max(w, h) > downsample:
        scale = downsample / max(w, h)
        ds_w, ds_h = int(w * scale), int(h * scale)
        print(f"\nDownsampling {w}x{h} → {ds_w}x{ds_h} for depth estimation")
        ds_img = img.resize((ds_w, ds_h), Image.LANCZOS)
        ds_b64 = image_to_b64(ds_img, fmt="JPEG")

        print(f"Depth estimation via /predict ({ds_w}x{ds_h}, single pass) ...")
        t0 = time.time()
        resp = req.post(
            f"{server}/predict",
            json={"image_url": f"data:image/jpeg;base64,{ds_b64}"},
            timeout=300,
        )
        if resp.status_code != 200:
            print(f"  ERROR ({resp.status_code})")
            try:
                err = resp.json()
                print(f"  {err.get('message', resp.text[:300])}")
            except Exception:
                print(f"  {resp.text[:300]}")
            sys.exit(1)
        result = resp.json()
        depth_b64 = result.get("result", result).get("depth_map")
        if not depth_b64:
            print("  ERROR: no depth_map in response")
            sys.exit(1)
        print(f"  Done in {time.time() - t0:.1f}s")

        depth_img = Image.open(BytesIO(base64.b64decode(depth_b64))).convert("L")
        # Upscale depth back to original size
        print(f"  Upscaling depth {depth_img.size[0]}x{depth_img.size[1]} → {w}x{h}")
        depth_img = depth_img.resize((w, h), Image.BILINEAR)
        return depth_img

    needs_tiling = w > tile_size or h > tile_size

    if not needs_tiling:
        # Single image prediction at full size
        img_b64 = image_to_b64(img, fmt="JPEG")
        print(f"\nDepth estimation via /predict ({w}x{h}) ...")
        t0 = time.time()
        resp = req.post(
            f"{server}/predict",
            json={"image_url": f"data:image/jpeg;base64,{img_b64}"},
            timeout=180,
        )
        if resp.status_code != 200:
            print(f"  ERROR ({resp.status_code})")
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
        return depth_img

    # Tiled prediction
    tiles, grid_rows, grid_cols = slice_into_tiles(img, tile_size, overlap)
    n_tiles = len(tiles)
    step = tile_size - overlap

    print(f"\nTiled depth estimation (per-tile /predict)")
    print(f"  Image {w}x{h} → {grid_cols}x{grid_rows} grid ({n_tiles} tiles)")

    t0 = time.time()
    tile_depths = {}
    for i, (r, c, tile_img) in enumerate(tiles):
        tw, th = tile_img.size
        tile_b64 = image_to_b64(tile_img, fmt="JPEG")
        print(f"  Tile {i+1}/{n_tiles} (row={r}, col={c}) ...", end=" ", flush=True)
        resp = req.post(
            f"{server}/predict",
            json={"image_url": f"data:image/jpeg;base64,{tile_b64}"},
            timeout=180,
        )
        if resp.status_code != 200:
            print("FAILED")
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

    print(f"  All tiles done in {time.time() - t0:.1f}s")

    # Align tile depths using overlap regions.
    # DA3MONO produces relative depth — each tile has its own scale/offset.
    # We align each tile to its already-aligned neighbors via least-squares
    # fit (scale + offset) in the overlap region.
    print("  Aligning tile depths across seams ...")
    aligned = {}  # (r, c) -> (scale, offset) such that aligned = raw * scale + offset
    aligned[(0, 0)] = (1.0, 0.0)  # anchor: first tile unchanged

    # BFS from (0,0) to align all tiles
    from collections import deque
    queue = deque([(0, 0)])
    visited = {(0, 0)}

    while queue:
        r0, c0 = queue.popleft()
        s0, o0 = aligned[(r0, c0)]
        d0 = tile_depths[(r0, c0)] * s0 + o0

        for dr, dc in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
            r1, c1 = r0 + dr, c0 + dc
            if (r1, c1) in visited or (r1, c1) not in tile_depths:
                continue

            d1_raw = tile_depths[(r1, c1)]

            # Find the overlapping pixel region between these two tiles
            # Tile positions
            x0_t0 = max(0, min(c0 * step, w - tile_size))
            y0_t0 = max(0, min(r0 * step, h - tile_size))
            x0_t1 = max(0, min(c1 * step, w - tile_size))
            y0_t1 = max(0, min(r1 * step, h - tile_size))

            th0, tw0 = tile_depths[(r0, c0)].shape
            th1, tw1 = d1_raw.shape

            # Overlap in global coords
            ox0 = max(x0_t0, x0_t1)
            oy0 = max(y0_t0, y0_t1)
            ox1 = min(x0_t0 + tw0, x0_t1 + tw1)
            oy1 = min(y0_t0 + th0, y0_t1 + th1)

            if ox1 <= ox0 or oy1 <= oy0:
                # No overlap — just propagate same transform
                aligned[(r1, c1)] = (s0, o0)
                visited.add((r1, c1))
                queue.append((r1, c1))
                continue

            # Extract overlap from both tiles (in local tile coords)
            ref_patch = d0[oy0 - y0_t0:oy1 - y0_t0, ox0 - x0_t0:ox1 - x0_t0].flatten()
            raw_patch = d1_raw[oy0 - y0_t1:oy1 - y0_t1, ox0 - x0_t1:ox1 - x0_t1].flatten()

            # Least-squares: ref = raw * scale + offset
            if len(raw_patch) > 10:
                A = np.column_stack([raw_patch, np.ones_like(raw_patch)])
                result_ls, _, _, _ = np.linalg.lstsq(A, ref_patch, rcond=None)
                s1, o1 = float(result_ls[0]), float(result_ls[1])
                # Sanity: don't allow extreme transforms
                if abs(s1) < 0.1 or abs(s1) > 10:
                    s1, o1 = 1.0, float(np.median(ref_patch) - np.median(raw_patch))
            else:
                s1, o1 = 1.0, 0.0

            aligned[(r1, c1)] = (s1, o1)
            visited.add((r1, c1))
            queue.append((r1, c1))

    # Apply alignment and stitch with overlap blending
    # First, compute aligned tiles and find global min/max
    aligned_tiles = {}
    for (r, c), raw in tile_depths.items():
        s, o = aligned.get((r, c), (1.0, 0.0))
        aligned_tiles[(r, c)] = raw * s + o

    all_min = min(d.min() for d in aligned_tiles.values())
    all_max = max(d.max() for d in aligned_tiles.values())
    depth_range = all_max - all_min if all_max > all_min else 1.0

    stitched_depth = np.zeros((h, w), dtype=np.float32)
    stitched_weight = np.zeros((h, w), dtype=np.float32)

    for (r, c), depth_arr in aligned_tiles.items():
        th, tw = depth_arr.shape
        x0 = max(0, min(c * step, w - tile_size))
        y0 = max(0, min(r * step, h - tile_size))

        norm = ((depth_arr - all_min) / depth_range * 255.0).clip(0, 255)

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

    mask = stitched_weight > 0
    stitched_depth[mask] /= stitched_weight[mask]

    return Image.fromarray(stitched_depth.clip(0, 255).astype(np.uint8), mode="L")


def get_depth_synthetic(img):
    w, h = img.size
    print("Generating synthetic depth map (gradient) ...")
    depth = np.tile(
        np.linspace(40, 220, h, dtype=np.float32).reshape(-1, 1),
        (1, w),
    )
    return Image.fromarray(depth.astype(np.uint8), mode="L")


def build_mesh_data(depth_img: Image.Image, mesh_resolution: int, depth_scale: float) -> str:
    """
    Build a 3D mesh from the depth map. Each pixel becomes a vertex
    at (x, depth, -y) with fixed UV coordinates. Returns a JSON string
    of {positions: [...], uvs: [...], indices: [...]}.
    """
    w, h = depth_img.size

    # Subsample depth to mesh_resolution
    if max(w, h) > mesh_resolution:
        scale = mesh_resolution / max(w, h)
        mw, mh = max(2, int(w * scale)), max(2, int(h * scale))
    else:
        mw, mh = w, h

    depth_small = np.array(depth_img.resize((mw, mh), Image.BILINEAR), dtype=np.float32)

    # Normalize depth to 0-1
    d_min, d_max = depth_small.min(), depth_small.max()
    if d_max > d_min:
        depth_norm = (depth_small - d_min) / (d_max - d_min)
    else:
        depth_norm = np.zeros_like(depth_small)

    # Build vertices: x across, z into screen, y = depth (up)
    aspect = w / h
    scene_w = 60 * (aspect if aspect <= 1 else 1)
    scene_h = 60 * (1 / aspect if aspect > 1 else 1)

    positions = []
    uvs = []
    for row in range(mh):
        for col in range(mw):
            u = col / (mw - 1)
            v = row / (mh - 1)
            x = (u - 0.5) * scene_w
            z = (v - 0.5) * scene_h
            # Depth as Y: white (1.0) = high Y, matching displacement map
            y = depth_norm[row, col] * depth_scale
            positions.extend([x, y, z])
            uvs.extend([u, 1.0 - v])

    # Build triangle indices
    indices = []
    for row in range(mh - 1):
        for col in range(mw - 1):
            i = row * mw + col
            # Two triangles per quad
            indices.extend([i, i + mw, i + 1])
            indices.extend([i + 1, i + mw, i + mw + 1])

    n_verts = mw * mh
    n_tris = len(indices) // 3
    print(f"  Mesh: {mw}x{mh} grid, {n_verts:,} vertices, {n_tris:,} triangles")

    # Encode as base64 binary buffers for compact transfer
    pos_arr = np.array(positions, dtype=np.float32)
    uv_arr = np.array(uvs, dtype=np.float32)
    idx_arr = np.array(indices, dtype=np.uint32)

    pos_b64 = base64.b64encode(pos_arr.tobytes()).decode()
    uv_b64 = base64.b64encode(uv_arr.tobytes()).decode()
    idx_b64 = base64.b64encode(idx_arr.tobytes()).decode()

    return pos_b64, uv_b64, idx_b64, n_verts, n_tris


def build_viewer_html(color_uri: str, depth_uri: str, depth_img: Image.Image,
                      width: int, height: int,
                      displacement_scale: float, mesh_resolution: int) -> str:
    print("Building 3D mesh from depth map ...")
    pos_b64, uv_b64, idx_b64, n_verts, n_tris = build_mesh_data(
        depth_img, mesh_resolution, displacement_scale)

    aspect = width / height

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>3D Aerial Viewer</title>
<style>
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{ background: #111; overflow: hidden; font-family: system-ui, sans-serif; }}
  canvas {{ display: block; }}
  #info {{
    position: fixed; top: 16px; left: 16px; color: #fff; font-size: 13px;
    background: rgba(0,0,0,0.6); padding: 10px 14px; border-radius: 8px;
    pointer-events: none; line-height: 1.5; z-index: 10;
  }}
  #controls {{
    position: fixed; bottom: 16px; left: 16px; color: #fff; font-size: 12px;
    background: rgba(0,0,0,0.6); padding: 10px 14px; border-radius: 8px;
    z-index: 10;
  }}
  #controls label {{ display: block; margin: 6px 0; }}
  #controls input[type=range] {{ width: 160px; vertical-align: middle; }}
  #controls button {{
    margin-top: 8px; padding: 6px 14px; border: 1px solid #666;
    background: #333; color: #fff; border-radius: 4px; cursor: pointer;
    font-size: 12px;
  }}
  #controls button:hover {{ background: #555; }}
  #controls button.active {{ background: #0066cc; border-color: #0088ff; }}
</style>
</head>
<body>

<div id="info">Loading...</div>

<div id="controls">
  <label>Depth: <input type="range" id="depthSlider" min="0" max="100" value="{int(displacement_scale)}">
    <span id="depthVal">{int(displacement_scale)}</span>
  </label>
  <div>
    <button id="btnMesh" class="active">3D Mesh</button>
    <button id="btnDisp">Displacement Map</button>
    <button id="btnInvert">Invert Depth</button>
    <button id="btnReset">Reset View</button>
  </div>
</div>

<script type="importmap">
{{
  "imports": {{
    "three": "https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js",
    "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.170.0/examples/jsm/"
  }}
}}
</script>

<script type="module">
import * as THREE from 'three';
import {{ OrbitControls }} from 'three/addons/controls/OrbitControls.js';

const info = document.getElementById('info');

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x111111);

const camera = new THREE.PerspectiveCamera(45, window.innerWidth / window.innerHeight, 0.01, 1000);
const renderer = new THREE.WebGLRenderer({{ antialias: true }});
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
document.body.appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.minDistance = 0.5;
controls.maxDistance = 300;
controls.maxPolarAngle = Math.PI * 0.7;
controls.minPolarAngle = Math.PI * 0.05;
controls.enablePan = true;
controls.panSpeed = 0.5;
controls.rotateSpeed = 0.4;

const ambient = new THREE.AmbientLight(0xffffff, 1.0);
scene.add(ambient);

const loader = new THREE.TextureLoader();

// --- Load textures ---
info.textContent = 'Loading textures...';
const colorTex = await new Promise((resolve, reject) => {{
  loader.load("{color_uri}", resolve, undefined, reject);
}});
colorTex.colorSpace = THREE.SRGBColorSpace;
colorTex.minFilter = THREE.LinearMipMapLinearFilter;
colorTex.magFilter = THREE.LinearFilter;
colorTex.anisotropy = renderer.capabilities.getMaxAnisotropy();

const depthTex = await new Promise((resolve, reject) => {{
  loader.load("{depth_uri}", resolve, undefined, reject);
}});

// --- Decode binary mesh data ---
function b64ToFloat32(b64) {{
  const bin = atob(b64);
  const buf = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) buf[i] = bin.charCodeAt(i);
  return new Float32Array(buf.buffer);
}}
function b64ToUint32(b64) {{
  const bin = atob(b64);
  const buf = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) buf[i] = bin.charCodeAt(i);
  return new Uint32Array(buf.buffer);
}}

// --- Mode A: 3D Mesh (depth baked into vertex positions) ---
info.textContent = 'Building 3D mesh...';
await new Promise(r => setTimeout(r, 0));

const meshPositions = b64ToFloat32("{pos_b64}");
const meshUvs = b64ToFloat32("{uv_b64}");
const meshIndices = b64ToUint32("{idx_b64}");

const meshGeometry = new THREE.BufferGeometry();
meshGeometry.setAttribute('position', new THREE.BufferAttribute(meshPositions, 3));
meshGeometry.setAttribute('uv', new THREE.BufferAttribute(meshUvs, 2));
meshGeometry.setIndex(new THREE.BufferAttribute(meshIndices, 1));
meshGeometry.computeVertexNormals();

// Store original Y positions for depth slider
const origY = new Float32Array(meshPositions.length / 3);
for (let i = 0; i < origY.length; i++) origY[i] = meshPositions[i * 3 + 1];

const meshMaterial = new THREE.MeshStandardMaterial({{
  map: colorTex,
  side: THREE.DoubleSide,
  roughness: 1.0,
  metalness: 0.0,
}});

const meshObj = new THREE.Mesh(meshGeometry, meshMaterial);

// --- Mode B: Displacement Map (flat plane) ---
const aspect = {aspect};
const planeW = 60 * (aspect >= 1 ? 1 : aspect);
const planeH = 60 * (aspect >= 1 ? 1 / aspect : 1);
const segsW = Math.min(1024, Math.round(planeW * 16));
const segsH = Math.min(1024, Math.round(planeH * 16));

const dispGeometry = new THREE.PlaneGeometry(planeW, planeH, segsW, segsH);
const dispMaterial = new THREE.MeshStandardMaterial({{
  map: colorTex,
  displacementMap: depthTex,
  displacementScale: {displacement_scale},
  side: THREE.FrontSide,
  roughness: 1.0,
  metalness: 0.0,
}});
const dispObj = new THREE.Mesh(dispGeometry, dispMaterial);
// Rotate plane to XZ (face up) so displacement goes along Y, matching the mesh
dispObj.rotation.x = -Math.PI / 2;

// --- State ---
let currentMode = 'mesh';
const initDepth = {displacement_scale};
scene.add(meshObj);

// Camera above, looking down at oblique angle (matching drone photo)
camera.position.set(0, 45, 50);
controls.target.set(0, -{displacement_scale * 0.5:.1f}, -5);
controls.update();

info.textContent = '{width}x{height} | {n_verts:,} verts | Drag to orbit, scroll to zoom';

// --- Depth slider ---
const depthSlider = document.getElementById('depthSlider');
const depthVal = document.getElementById('depthVal');
depthSlider.addEventListener('input', () => {{
  const v = parseFloat(depthSlider.value);
  depthVal.textContent = Math.round(v);
  if (currentMode === 'mesh') {{
    // Scale vertex Y positions
    const scale = v / initDepth;
    const pos = meshGeometry.attributes.position.array;
    for (let i = 0; i < origY.length; i++) {{
      pos[i * 3 + 1] = origY[i] * scale;
    }}
    meshGeometry.attributes.position.needsUpdate = true;
    meshGeometry.computeVertexNormals();
  }} else {{
    dispMaterial.displacementScale = v;
  }}
}});

// --- Mode toggle ---
const btnMesh = document.getElementById('btnMesh');
const btnDisp = document.getElementById('btnDisp');

function setMode(mode) {{
  currentMode = mode;
  scene.remove(meshObj);
  scene.remove(dispObj);
  if (mode === 'mesh') {{
    scene.add(meshObj);
    btnMesh.classList.add('active');
    btnDisp.classList.remove('active');
    // Apply current slider to mesh
    const scale = parseFloat(depthSlider.value) / initDepth;
    const pos = meshGeometry.attributes.position.array;
    for (let i = 0; i < origY.length; i++) pos[i * 3 + 1] = origY[i] * scale;
    meshGeometry.attributes.position.needsUpdate = true;
    meshGeometry.computeVertexNormals();
  }} else {{
    scene.add(dispObj);
    btnDisp.classList.add('active');
    btnMesh.classList.remove('active');
    dispMaterial.displacementScale = parseFloat(depthSlider.value);
  }}
}}

btnMesh.addEventListener('click', () => setMode('mesh'));
btnDisp.addEventListener('click', () => setMode('disp'));

let depthInverted = false;
const btnInvert = document.getElementById('btnInvert');
btnInvert.addEventListener('click', () => {{
  depthInverted = !depthInverted;
  btnInvert.classList.toggle('active', depthInverted);
  // Flip mesh vertex Y positions
  const pos = meshGeometry.attributes.position.array;
  const maxY = initDepth;
  for (let i = 0; i < origY.length; i++) {{
    origY[i] = maxY - origY[i];
    pos[i * 3 + 1] = origY[i] * (parseFloat(depthSlider.value) / initDepth);
  }}
  meshGeometry.attributes.position.needsUpdate = true;
  meshGeometry.computeVertexNormals();
  // Flip displacement: negate scale
  dispMaterial.displacementScale = -dispMaterial.displacementScale;
}});

const btnReset = document.getElementById('btnReset');
btnReset.addEventListener('click', () => {{
  camera.position.set(0, 45, 50);
  controls.target.set(0, -{displacement_scale * 0.5:.1f}, -5);
  controls.update();
}});

// --- Scroll zoom: move camera toward/away from mesh directly ---
renderer.domElement.addEventListener('wheel', (e) => {{
  e.preventDefault();
  const dir = new THREE.Vector3();
  camera.getWorldDirection(dir);
  const speed = Math.max(0.5, camera.position.length() * 0.08);
  const delta = e.deltaY > 0 ? -speed : speed;
  camera.position.addScaledVector(dir, delta);
  controls.target.addScaledVector(dir, delta);
}}, {{ passive: false }});

// --- Animate ---
function animate() {{
  requestAnimationFrame(animate);
  controls.update();
  renderer.render(scene, camera);
}}
animate();

window.addEventListener('resize', () => {{
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
}});
</script>
</body>
</html>"""


def main():
    parser = argparse.ArgumentParser(
        description="Image → 3D Parallax Viewer (Three.js)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("image", help="Image URL or local file path")
    parser.add_argument("-o", "--output", help="Output HTML path (default: auto-generated)")
    parser.add_argument("--server", help="Server URL for depth estimation (e.g. http://localhost:8080)")
    parser.add_argument("--downsample", type=int, default=0,
                        help="Downsample image to this max dimension for depth estimation "
                             "(e.g. 2048). Sends one image instead of tiling. "
                             "Produces globally-consistent depth. 0 = disabled (use tiling).")
    parser.add_argument("--tile-size", type=int, default=1024, help="Tile size for large images (default: 1024)")
    parser.add_argument("--overlap", type=int, default=64, help="Tile overlap in pixels (default: 64)")
    parser.add_argument("--depth-scale", type=float, default=15.0,
                        help="Depth extrusion scale (default: 15)")
    parser.add_argument("--mesh-res", type=int, default=512,
                        help="Mesh grid resolution (default: 512). Higher = more detail but larger file.")
    parser.add_argument("--max-texture", type=int, default=4096,
                        help="Max texture size for the HTML file (default: 4096). "
                             "Larger images are downsampled for the viewer texture.")
    parser.add_argument("--save-depth", action="store_true",
                        help="Also save the depth map as a PNG")
    parser.add_argument("--no-open", action="store_true", help="Don't auto-open in browser")
    args = parser.parse_args()

    img = load_image(args.image)
    w, h = img.size
    print(f"Image: {w}x{h}")

    # Get depth
    if args.server:
        depth_img = get_depth_from_server(img, args.server.rstrip("/"),
                                          args.tile_size, args.overlap,
                                          downsample=args.downsample)
    else:
        depth_img = get_depth_synthetic(img)

    if args.save_depth:
        depth_path = args.output.replace(".html", "_depth.png") if args.output else "depth.png"
        depth_img.save(depth_path)
        print(f"Depth map saved: {depth_path}")

    # Downsample for HTML embedding if needed
    viewer_img = img
    viewer_depth = depth_img
    if max(w, h) > args.max_texture:
        scale = args.max_texture / max(w, h)
        new_w, new_h = int(w * scale), int(h * scale)
        print(f"Downsampling textures for viewer: {w}x{h} → {new_w}x{new_h}")
        viewer_img = img.resize((new_w, new_h), Image.LANCZOS)
        viewer_depth = depth_img.resize((new_w, new_h), Image.BILINEAR)
    else:
        new_w, new_h = w, h

    # Build data URIs
    print("Encoding textures ...")
    color_uri = image_to_data_uri(viewer_img, fmt="JPEG")
    depth_uri = image_to_data_uri(viewer_depth, fmt="PNG")

    # Generate HTML with both modes
    html = build_viewer_html(color_uri, depth_uri, viewer_depth, new_w, new_h,
                             args.depth_scale, args.mesh_res)

    # Write output
    if args.output:
        out_path = args.output
    else:
        out_path = str(Path(args.image).stem) + "_3d.html" if not args.image.startswith("http") else "output_3d.html"

    Path(out_path).write_text(html)
    size_mb = len(html) / (1024 * 1024)
    print(f"\nSaved: {out_path} ({size_mb:.1f} MB)")
    print("Controls: drag to orbit, scroll to zoom")

    if not args.no_open:
        print("Opening in browser ...")
        webbrowser.open(f"file://{os.path.abspath(out_path)}")


if __name__ == "__main__":
    main()

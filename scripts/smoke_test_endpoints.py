#!/usr/bin/env python3
"""Smoke test for RI3D, MVControl, and DA3 endpoints.

Usage:
    python scripts/smoke_test_endpoints.py [SERVER_URL]

Defaults to the Cloud Run service URL from gcloud if not provided.
Tests all new endpoints with real payloads and verifies responses decode correctly.
"""

import base64
import json
import os
import sys
import time
from io import BytesIO
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image


def encode_array(arr: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(arr).tobytes()).decode("ascii")


def make_test_image(h=64, w=64):
    """Create a small random test image."""
    arr = np.random.randint(50, 200, (h, w, 3), dtype=np.uint8)
    return arr


def post_json(url, payload, timeout=120):
    """POST JSON and return parsed response."""
    data = json.dumps(payload).encode("utf-8")
    req = Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def test_health(server_url):
    """Test /health endpoint."""
    print("  GET /health ... ", end="", flush=True)
    req = Request(f"{server_url}/health")
    with urlopen(req, timeout=30) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    print(f"OK (status={body['status']}, model={body['model_status']})")
    return body


def test_ri3d_repair(server_url):
    """Test /ri3d/repair endpoint."""
    print("  POST /ri3d/repair ... ", end="", flush=True)
    image = make_test_image()

    payload = {
        "image": encode_array(image),
        "image_shape": list(image.shape),
        "mode": "repair",
    }

    t0 = time.time()
    result = post_json(f"{server_url}/ri3d/repair", payload)
    elapsed = time.time() - t0

    # Verify response
    assert "image" in result, f"Missing 'image' in response: {list(result.keys())}"
    assert "image_shape" in result, f"Missing 'image_shape' in response"
    assert result["image_shape"] == [64, 64, 3], f"Wrong shape: {result['image_shape']}"

    decoded = base64.b64decode(result["image"])
    recovered = np.frombuffer(decoded, dtype=np.uint8).reshape(result["image_shape"])
    assert recovered.shape == (64, 64, 3)

    print(f"OK ({elapsed:.1f}s, shape={recovered.shape})")


def test_ri3d_inpaint(server_url):
    """Test /ri3d/inpaint endpoint."""
    print("  POST /ri3d/inpaint ... ", end="", flush=True)
    image = make_test_image()

    # Create a hole mask
    mask = np.zeros((64, 64), dtype=bool)
    mask[20:40, 20:40] = True
    image[mask] = 0  # Black out the hole

    payload = {
        "image": encode_array(image),
        "image_shape": list(image.shape),
        "mode": "inpaint",
        "buffer_hole_mask": encode_array(mask),
        "buffer_hole_mask_shape": list(mask.shape),
        "buffer_hole_mask_dtype": "bool",
    }

    t0 = time.time()
    result = post_json(f"{server_url}/ri3d/inpaint", payload)
    elapsed = time.time() - t0

    assert result["image_shape"] == [64, 64, 3]
    decoded = base64.b64decode(result["image"])
    recovered = np.frombuffer(decoded, dtype=np.uint8).reshape(result["image_shape"])

    # Check holes were filled
    hole_pixels = recovered[mask]
    assert hole_pixels.sum() > 0, "Inpaint didn't fill the holes"

    print(f"OK ({elapsed:.1f}s, holes filled)")


def test_mvcontrol_generate(server_url):
    """Test /mvcontrol/generate endpoint."""
    print("  POST /mvcontrol/generate ... ", end="", flush=True)

    cond = make_test_image()
    depth = np.random.rand(64, 64).astype(np.float32) * 10
    normal = np.random.randn(64, 64, 3).astype(np.float32)
    pose = np.eye(4, dtype=np.float32)

    payload = {
        "prompt": "test scene",
        "guidance_scale": 7.5,
        "num_steps": 10,
        "num_views": 2,
        "views": [
            {
                "conditioning": encode_array(cond),
                "conditioning_shape": list(cond.shape),
                "depth": encode_array(depth),
                "depth_shape": list(depth.shape),
                "normal": encode_array(normal),
                "normal_shape": list(normal.shape),
                "camera_pose": pose.tolist(),
            },
            {
                "conditioning": encode_array(cond),
                "conditioning_shape": list(cond.shape),
                "depth": encode_array(depth),
                "depth_shape": list(depth.shape),
                "normal": encode_array(normal),
                "normal_shape": list(normal.shape),
                "camera_pose": pose.tolist(),
            },
        ],
    }

    t0 = time.time()
    result = post_json(f"{server_url}/mvcontrol/generate", payload)
    elapsed = time.time() - t0

    assert "images" in result, f"Missing 'images': {list(result.keys())}"
    assert len(result["images"]) == 2, f"Expected 2 views, got {len(result['images'])}"

    for i, view in enumerate(result["images"]):
        assert "data" in view, f"View {i} missing 'data'"
        assert "shape" in view, f"View {i} missing 'shape'"
        decoded = base64.b64decode(view["data"])
        recovered = np.frombuffer(decoded, dtype=np.uint8).reshape(view["shape"])
        assert recovered.shape == (64, 64, 3), f"View {i} wrong shape: {recovered.shape}"

    print(f"OK ({elapsed:.1f}s, {len(result['images'])} views)")


def test_da3_data_uri(server_url):
    """Test /predict with a data URI (the new local image path)."""
    print("  POST /predict (data URI) ... ", end="", flush=True)

    # Create a test image and encode as data URI
    img = Image.fromarray(make_test_image(128, 128))
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=95)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    data_uri = f"data:image/jpeg;base64,{b64}"

    payload = {
        "image_url": data_uri,
        "params": {"metric": True, "max_size": 128},
    }

    t0 = time.time()
    result = post_json(f"{server_url}/predict", payload, timeout=180)
    elapsed = time.time() - t0

    res = result.get("result", result)
    assert "depth_map" in res, f"Missing depth_map: {list(res.keys())}"
    assert "confidence_map" in res, f"Missing confidence_map"
    assert "width" in res and "height" in res

    # Decode depth map — model may resize, so use returned dimensions
    w, h = res["width"], res["height"]
    depth_bytes = base64.b64decode(res["depth_map"])
    expected_size = h * w * 4  # float32
    actual_size = len(depth_bytes)
    assert actual_size == expected_size, (
        f"Depth buffer size mismatch: got {actual_size} bytes, "
        f"expected {expected_size} ({w}x{h} float32)"
    )
    depth = np.frombuffer(depth_bytes, dtype=np.float32).reshape(h, w)

    print(f"OK ({elapsed:.1f}s, depth {depth.shape}, range [{depth.min():.2f}, {depth.max():.2f}]m)")


def main():
    if len(sys.argv) > 1:
        server_url = sys.argv[1].rstrip("/")
    else:
        # Try to get from gcloud
        import subprocess
        try:
            result = subprocess.run(
                ["gcloud", "run", "services", "describe", "model-playground",
                 "--region", "us-central1", "--format", "value(status.url)"],
                capture_output=True, text=True, check=True,
            )
            server_url = result.stdout.strip()
        except Exception:
            server_url = "http://localhost:8080"

    print(f"Smoke testing: {server_url}\n")

    # Health check first
    try:
        health = test_health(server_url)
    except Exception as e:
        print(f"FAIL - server unreachable: {e}")
        sys.exit(1)

    print()

    tests = [
        ("RI3D Repair", test_ri3d_repair),
        ("RI3D Inpaint", test_ri3d_inpaint),
        ("MVControl Generate", test_mvcontrol_generate),
        ("DA3 Data URI", test_da3_data_uri),
    ]

    passed = 0
    failed = 0

    for name, test_fn in tests:
        try:
            test_fn(server_url)
            passed += 1
        except Exception as e:
            print(f"FAIL: {e}")
            failed += 1

    print(f"\n{'='*50}")
    print(f"Results: {passed} passed, {failed} failed out of {len(tests)}")

    if failed > 0:
        sys.exit(1)
    print("All endpoints working!")


if __name__ == "__main__":
    main()

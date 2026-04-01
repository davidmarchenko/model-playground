#!/usr/bin/env python3
"""
Tests for the /stitch endpoint.

Uses mocked depth model to test:
- Base64 tile decoding
- Grid validation (gaps, duplicates, limits)
- Overlap validation
- RGB and grayscale blending
- Response encoding

Run with: pytest tests/test_stitch_endpoint.py -v
"""

import base64
import sys
from io import BytesIO
from unittest.mock import MagicMock
import numpy as np
from PIL import Image
import pytest


# =============================================================================
# Mock the models module BEFORE importing server
# =============================================================================

# Create mock model
mock_model_instance = MagicMock()

def mock_predict(image, **kwargs):
    """Return a fake depth map based on image brightness."""
    img_array = np.array(image.convert("L"), dtype=np.float32)
    depth = img_array / 255.0
    depth_uint8 = (depth * 255).astype(np.uint8)
    depth_img = Image.fromarray(depth_uint8)
    buffer = BytesIO()
    depth_img.save(buffer, format="PNG")
    depth_b64 = base64.b64encode(buffer.getvalue()).decode()
    return {
        "depth_map": depth_b64,
        "depth_min": float(depth.min()),
        "depth_max": float(depth.max()),
    }

mock_model_instance.predict = mock_predict
mock_model_instance.name = "mock-depth-model"
mock_model_instance.load = MagicMock()

# Mock the models module
mock_models_module = MagicMock()
mock_models_module.get_model = MagicMock(return_value=mock_model_instance)
mock_models_module.MODELS = {"mock-depth-model": mock_model_instance}
mock_models_module.list_models = MagicMock(return_value=["mock-depth-model"])

# Insert mock before importing server
sys.modules['models'] = mock_models_module
sys.modules['models.depth_anything_3'] = MagicMock()

# Now we can import server
from server import app, blend_overlap, stitch_grid


# =============================================================================
# Test Fixtures
# =============================================================================

@pytest.fixture
def client():
    """Create FastAPI test client with mocked model."""
    from fastapi.testclient import TestClient

    # Patch the global model variable in server
    import server
    server.model = mock_model_instance

    return TestClient(app)


def create_test_tile(width=64, height=64, color=(128, 128, 128)):
    """Create a test tile image and return as base64."""
    img = Image.new("RGB", (width, height), color)
    buffer = BytesIO()
    img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


def create_gradient_tile(width=64, height=64, direction="horizontal"):
    """Create a gradient tile for testing blending."""
    img = Image.new("RGB", (width, height))
    pixels = img.load()

    for y in range(height):
        for x in range(width):
            if direction == "horizontal":
                val = int(255 * x / width)
            else:
                val = int(255 * y / height)
            pixels[x, y] = (val, val, val)

    buffer = BytesIO()
    img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


# =============================================================================
# Validation Tests
# =============================================================================

class TestStitchValidation:
    """Test request validation."""

    def test_empty_tiles_rejected(self, client):
        """Should reject request with no tiles."""
        response = client.post("/stitch", json={"tiles": []})
        assert response.status_code == 400
        data = response.json()
        assert data["code"] == "INVALID_PARAMETERS"
        assert "No tiles" in data["message"]

    def test_tile_missing_url_and_data(self, client):
        """Should reject tile without url or data."""
        response = client.post("/stitch", json={
            "tiles": [{"row": 0, "col": 0}]
        })
        assert response.status_code == 400
        data = response.json()
        assert "neither 'url' nor 'data'" in data["message"]

    def test_tile_with_both_url_and_data(self, client):
        """Should reject tile with both url and data."""
        response = client.post("/stitch", json={
            "tiles": [{
                "url": "https://example.com/tile.png",
                "data": create_test_tile(),
                "row": 0,
                "col": 0
            }]
        })
        assert response.status_code == 400
        data = response.json()
        assert "both 'url' and 'data'" in data["message"]

    def test_negative_row_rejected(self, client):
        """Should reject negative row values."""
        response = client.post("/stitch", json={
            "tiles": [{"data": create_test_tile(), "row": -1, "col": 0}]
        })
        assert response.status_code == 400
        data = response.json()
        assert "non-negative" in data["message"]

    def test_negative_col_rejected(self, client):
        """Should reject negative col values."""
        response = client.post("/stitch", json={
            "tiles": [{"data": create_test_tile(), "row": 0, "col": -1}]
        })
        assert response.status_code == 400
        data = response.json()
        assert "non-negative" in data["message"]

    def test_duplicate_positions_rejected(self, client):
        """Should reject duplicate tile positions."""
        tile = create_test_tile()
        response = client.post("/stitch", json={
            "tiles": [
                {"data": tile, "row": 0, "col": 0},
                {"data": tile, "row": 0, "col": 0},  # Duplicate
            ]
        })
        assert response.status_code == 400
        data = response.json()
        assert "Duplicate" in data["message"]

    def test_grid_gap_rejected(self, client):
        """Should reject grid with missing positions."""
        tile = create_test_tile()
        response = client.post("/stitch", json={
            "tiles": [
                {"data": tile, "row": 0, "col": 0},
                {"data": tile, "row": 0, "col": 1},
                # Missing (1, 0) and (1, 1)
                {"data": tile, "row": 2, "col": 0},
                {"data": tile, "row": 2, "col": 1},
            ]
        })
        assert response.status_code == 400
        data = response.json()
        assert "missing" in data["message"].lower()

    def test_too_many_tiles_rejected(self, client):
        """Should reject more than MAX_TILES."""
        tile = create_test_tile(32, 32)
        tiles = [{"data": tile, "row": r, "col": c}
                 for r in range(6) for c in range(6)]  # 36 tiles
        response = client.post("/stitch", json={"tiles": tiles})
        assert response.status_code == 400
        data = response.json()
        assert "Too many tiles" in data["message"]

    def test_grid_too_large_rejected(self, client):
        """Should reject grid exceeding MAX_GRID_DIM."""
        tile = create_test_tile(32, 32)
        # 6x1 grid exceeds 5x5 limit
        tiles = [{"data": tile, "row": r, "col": 0} for r in range(6)]
        response = client.post("/stitch", json={"tiles": tiles})
        assert response.status_code == 400
        data = response.json()
        assert "too large" in data["message"].lower()

    def test_different_tile_sizes_rejected(self, client):
        """Should reject tiles with different sizes."""
        response = client.post("/stitch", json={
            "tiles": [
                {"data": create_test_tile(64, 64), "row": 0, "col": 0},
                {"data": create_test_tile(128, 128), "row": 0, "col": 1},
            ]
        })
        assert response.status_code == 400
        data = response.json()
        assert "different sizes" in data["message"]

    def test_overlap_too_large_rejected(self, client):
        """Should reject overlap >= tile size."""
        tile = create_test_tile(64, 64)
        response = client.post("/stitch", json={
            "tiles": [
                {"data": tile, "row": 0, "col": 0},
                {"data": tile, "row": 0, "col": 1},
            ],
            "overlap": 64  # Equal to tile size
        })
        assert response.status_code == 400
        data = response.json()
        assert "Overlap" in data["message"]


# =============================================================================
# Success Tests
# =============================================================================

class TestStitchSuccess:
    """Test successful stitching operations."""

    def test_single_tile(self, client):
        """Single tile should work (no stitching needed)."""
        tile = create_test_tile(64, 64, (200, 100, 50))
        response = client.post("/stitch", json={
            "tiles": [{"data": tile, "row": 0, "col": 0}],
            "overlap": 0
        })
        assert response.status_code == 200
        data = response.json()

        assert data["width"] == 64
        assert data["height"] == 64
        assert data["grid_size"] == {"rows": 1, "cols": 1}
        assert data["tiles_processed"] == 1
        assert "stitched_depth_map" in data
        assert "stitched_image" in data

    def test_2x2_grid_no_overlap(self, client):
        """2x2 grid without overlap."""
        tile = create_test_tile(64, 64)
        response = client.post("/stitch", json={
            "tiles": [
                {"data": tile, "row": 0, "col": 0},
                {"data": tile, "row": 0, "col": 1},
                {"data": tile, "row": 1, "col": 0},
                {"data": tile, "row": 1, "col": 1},
            ],
            "overlap": 0
        })
        assert response.status_code == 200
        data = response.json()

        assert data["width"] == 128  # 64 * 2
        assert data["height"] == 128
        assert data["grid_size"] == {"rows": 2, "cols": 2}
        assert data["tiles_processed"] == 4

    def test_2x2_grid_with_overlap(self, client):
        """2x2 grid with overlap blending."""
        tile = create_test_tile(64, 64)
        overlap = 16
        response = client.post("/stitch", json={
            "tiles": [
                {"data": tile, "row": 0, "col": 0},
                {"data": tile, "row": 0, "col": 1},
                {"data": tile, "row": 1, "col": 0},
                {"data": tile, "row": 1, "col": 1},
            ],
            "overlap": overlap
        })
        assert response.status_code == 200
        data = response.json()

        # With overlap: 64 + (64 - overlap) = 64 + 48 = 112
        expected_size = 64 + (64 - overlap)
        assert data["width"] == expected_size
        assert data["height"] == expected_size

    def test_3x2_grid(self, client):
        """Non-square grid (3 rows, 2 cols)."""
        tile = create_test_tile(64, 64)
        response = client.post("/stitch", json={
            "tiles": [
                {"data": tile, "row": 0, "col": 0},
                {"data": tile, "row": 0, "col": 1},
                {"data": tile, "row": 1, "col": 0},
                {"data": tile, "row": 1, "col": 1},
                {"data": tile, "row": 2, "col": 0},
                {"data": tile, "row": 2, "col": 1},
            ],
            "overlap": 0
        })
        assert response.status_code == 200
        data = response.json()

        assert data["width"] == 128   # 2 cols * 64
        assert data["height"] == 192  # 3 rows * 64
        assert data["grid_size"] == {"rows": 3, "cols": 2}

    def test_output_is_valid_png(self, client):
        """Output should be valid base64 PNG."""
        tile = create_test_tile(64, 64)
        response = client.post("/stitch", json={
            "tiles": [{"data": tile, "row": 0, "col": 0}],
            "overlap": 0,
        })
        assert response.status_code == 200
        data = response.json()

        # Decode and verify depth map
        depth_bytes = base64.b64decode(data["stitched_depth_map"])
        depth_img = Image.open(BytesIO(depth_bytes))
        assert depth_img.format == "PNG"
        assert depth_img.size == (64, 64)

        # Decode and verify stitched image
        image_bytes = base64.b64decode(data["stitched_image"])
        image_img = Image.open(BytesIO(image_bytes))
        assert image_img.format == "PNG"
        assert image_img.size == (64, 64)

    def test_height_scale_applied(self, client):
        """Height scale (gamma) should affect depth values."""
        tile = create_gradient_tile(64, 64)

        # Normal
        resp1 = client.post("/stitch", json={
            "tiles": [{"data": tile, "row": 0, "col": 0}],
            "height_scale": 1.0,
            "invert": False,
            "normalize_global": True,
            "overlap": 0,
        })

        # Exaggerated
        resp2 = client.post("/stitch", json={
            "tiles": [{"data": tile, "row": 0, "col": 0}],
            "height_scale": 2.0,
            "invert": False,
            "normalize_global": True,
            "overlap": 0,
        })

        assert resp1.status_code == 200
        assert resp2.status_code == 200

        # Depth maps should be different
        d1 = base64.b64decode(resp1.json()["stitched_depth_map"])
        d2 = base64.b64decode(resp2.json()["stitched_depth_map"])

        arr1 = np.array(Image.open(BytesIO(d1)))
        arr2 = np.array(Image.open(BytesIO(d2)))

        # With gamma < 1 (height_scale > 1), values should differ
        assert not np.array_equal(arr1, arr2)

    def test_invert_option(self, client):
        """Invert option should flip depth values."""
        tile = create_gradient_tile(64, 64)

        resp_normal = client.post("/stitch", json={
            "tiles": [{"data": tile, "row": 0, "col": 0}],
            "invert": False,
            "overlap": 0,
        })

        resp_inverted = client.post("/stitch", json={
            "tiles": [{"data": tile, "row": 0, "col": 0}],
            "invert": True,
            "overlap": 0,
        })

        d_normal = np.array(Image.open(BytesIO(
            base64.b64decode(resp_normal.json()["stitched_depth_map"])
        )))
        d_inverted = np.array(Image.open(BytesIO(
            base64.b64decode(resp_inverted.json()["stitched_depth_map"])
        )))

        # Inverted should be approximately 255 - normal
        np.testing.assert_array_almost_equal(
            d_inverted.astype(float),
            255 - d_normal.astype(float),
            decimal=0
        )


# =============================================================================
# Blend Function Tests
# =============================================================================

class TestBlendFunction:
    """Test the blend_overlap function directly."""

    def test_grayscale_horizontal_blend(self):
        """Grayscale horizontal blending."""
        left = np.ones((100, 100), dtype=np.uint8) * 255
        right = np.zeros((100, 100), dtype=np.uint8)

        result = blend_overlap(left, right, 20, axis=1)

        assert result.shape == (100, 180)
        # Left edge should be 255
        assert result[50, 0] == 255
        # Right edge should be 0
        assert result[50, 179] == 0
        # Blend region should transition smoothly
        assert 255 > result[50, 85] > 0

    def test_rgb_horizontal_blend(self):
        """RGB horizontal blending."""
        left = np.ones((100, 100, 3), dtype=np.uint8) * 255
        right = np.zeros((100, 100, 3), dtype=np.uint8)

        result = blend_overlap(left, right, 20, axis=1)

        assert result.shape == (100, 180, 3)
        assert result.dtype == np.uint8

    def test_vertical_blend(self):
        """Vertical blending."""
        top = np.ones((100, 100, 3), dtype=np.uint8) * 255
        bottom = np.zeros((100, 100, 3), dtype=np.uint8)

        result = blend_overlap(top, bottom, 20, axis=0)

        assert result.shape == (180, 100, 3)

    def test_zero_overlap(self):
        """Zero overlap should just concatenate."""
        left = np.ones((100, 100), dtype=np.uint8) * 255
        right = np.zeros((100, 100), dtype=np.uint8)

        result = blend_overlap(left, right, 0, axis=1)

        assert result.shape == (100, 200)
        # Should be hard edge at 100
        assert result[50, 99] == 255
        assert result[50, 100] == 0


# =============================================================================
# Stitch Grid Tests
# =============================================================================

class TestStitchGrid:
    """Test the stitch_grid function."""

    def test_2x2_stitch(self):
        """2x2 grid stitching."""
        # Create tiles with different values to verify positioning
        tiles = {
            (0, 0): np.full((64, 64), 100, dtype=np.uint8),
            (0, 1): np.full((64, 64), 150, dtype=np.uint8),
            (1, 0): np.full((64, 64), 200, dtype=np.uint8),
            (1, 1): np.full((64, 64), 250, dtype=np.uint8),
        }

        result = stitch_grid(tiles, rows=2, cols=2, overlap=0)

        assert result.shape == (128, 128)
        # Check corners match original tiles
        assert result[0, 0] == 100      # Top-left
        assert result[0, 127] == 150    # Top-right
        assert result[127, 0] == 200    # Bottom-left
        assert result[127, 127] == 250  # Bottom-right

    def test_stitch_with_overlap(self):
        """Stitching with overlap reduces dimensions."""
        tiles = {
            (0, 0): np.full((64, 64), 100, dtype=np.uint8),
            (0, 1): np.full((64, 64), 200, dtype=np.uint8),
        }

        result = stitch_grid(tiles, rows=1, cols=2, overlap=16)

        # Width should be 64 + (64 - 16) = 112
        assert result.shape == (64, 112)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

#!/usr/bin/env python3
"""
Comprehensive tests for the /splat endpoint, PLY export, camera pose generation,
and DepthSplatWrapper fallback path.

Covers:
- export_ply: header format, binary layout, multi-point, edge cases, dtype coercion
- generate_camera_poses: shapes, normalization, rotation properties, non-square tiles, clamping
- DepthSplatWrapper._generate_from_depth: output shapes, color extraction, subsampling,
  zero-depth handling, identity transforms, world coordinate correctness
- /splat endpoint: all validation paths, successful end-to-end (mocked model),
  mismatched depth/RGB sizes, response structure, error codes

Run with: pytest tests/test_splat_endpoint.py -v
"""

import base64
import struct
import sys
from io import BytesIO
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PIL import Image

# =============================================================================
# Mock heavy deps so tests run without torch / GPU / depthsplat installed
# =============================================================================

if "torch" not in sys.modules:
    sys.modules["torch"] = MagicMock()
    sys.modules["torch.nn"] = MagicMock()
    sys.modules["torch.nn.functional"] = MagicMock()

# Mock depth_anything_3 so importing server/models doesn't pull in heavy deps.
# We must keep models as a real package (so models.depth_splat imports work).
sys.modules.setdefault("models.depth_anything_3", MagicMock())

# Ensure the models package __init__ can be imported — it tries to import
# depth_anything_3 which we've already mocked above.
import models  # noqa: E402  — real package, mocked submodule

# Patch the registry functions that server.py imports at module level
if not hasattr(models, '_test_patched'):
    _mock_model = MagicMock()
    _mock_model.name = "mock-depth-model"
    _mock_model.predict = MagicMock(return_value={
        "depth_map": "",
        "depth_min": 0.0,
        "depth_max": 1.0,
    })
    _mock_model.load = MagicMock()
    models.get_model = MagicMock(return_value=_mock_model)
    models.MODELS = {"mock-depth-model": _mock_model}
    models.list_models = MagicMock(return_value=["mock-depth-model"])
    models._test_patched = True

from models.depth_splat import (
    DepthSplatWrapper,
    export_ply,
    generate_camera_poses,
)


# =============================================================================
# Helpers
# =============================================================================

def make_tile_b64(width=64, height=64, color=(128, 128, 128)):
    """Create a base64-encoded RGB PNG tile."""
    img = Image.new("RGB", (width, height), color)
    buf = BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def make_depth_b64(width=64, height=64, value=128):
    """Create a base64-encoded grayscale depth PNG."""
    img = Image.new("L", (width, height), value)
    buf = BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def make_gradient_depth_b64(width=64, height=64):
    """Create a depth tile with a vertical gradient (top=0, bottom=255)."""
    arr = np.tile(np.linspace(0, 255, height, dtype=np.uint8).reshape(-1, 1), (1, width))
    img = Image.fromarray(arr, mode="L")
    buf = BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def parse_ply(ply_bytes: bytes):
    """Parse PLY bytes into header string and per-point float array."""
    header_end = ply_bytes.index(b"end_header\n") + len(b"end_header\n")
    header = ply_bytes[:header_end].decode("ascii")
    binary = ply_bytes[header_end:]
    n_floats = len(binary) // 4
    values = struct.unpack(f"<{n_floats}f", binary) if n_floats > 0 else ()
    return header, values


def make_splat_wrapper_fallback():
    """Create a DepthSplatWrapper that uses the depth-based fallback (no neural model)."""
    w = DepthSplatWrapper()
    # Don't call load() — model stays None, so generate_splat uses fallback
    return w


# =============================================================================
# PLY Export Tests
# =============================================================================

class TestExportPly:
    """Tests for the export_ply serialization function."""

    def test_header_format(self):
        """Header must start with 'ply' and contain required fields."""
        n = 5
        ply = export_ply(
            np.zeros((n, 3)), np.zeros((n, 3)),
            np.zeros(n), np.zeros((n, 3)), np.zeros((n, 4)),
        )
        header, _ = parse_ply(ply)
        assert header.startswith("ply\n")
        assert "format binary_little_endian 1.0" in header
        assert f"element vertex {n}" in header
        # All 17 properties must be declared
        for prop in ["x", "y", "z", "nx", "ny", "nz",
                      "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
                      "scale_0", "scale_1", "scale_2",
                      "rot_0", "rot_1", "rot_2", "rot_3"]:
            assert f"property float {prop}" in header

    def test_binary_data_size(self):
        """Binary section must be exactly N * 17 * 4 bytes."""
        for n in [1, 7, 100]:
            ply = export_ply(
                np.random.randn(n, 3), np.random.rand(n, 3),
                np.random.rand(n), np.random.randn(n, 3), np.random.randn(n, 4),
            )
            header_end = ply.index(b"end_header\n") + len(b"end_header\n")
            assert len(ply[header_end:]) == n * 17 * 4

    def test_single_point_roundtrip(self):
        """Verify exact float values survive serialization for one point."""
        means = np.array([[1.5, -2.5, 3.5]], dtype=np.float32)
        colors = np.array([[0.1, 0.2, 0.3]], dtype=np.float32)
        opacities = np.array([0.75], dtype=np.float32)
        scales = np.array([[-1.0, -2.0, -3.0]], dtype=np.float32)
        rotations = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)

        _, vals = parse_ply(export_ply(means, colors, opacities, scales, rotations))

        assert len(vals) == 17
        # xyz
        assert vals[0] == pytest.approx(1.5)
        assert vals[1] == pytest.approx(-2.5)
        assert vals[2] == pytest.approx(3.5)
        # normals always zero
        assert vals[3] == pytest.approx(0.0)
        assert vals[4] == pytest.approx(0.0)
        assert vals[5] == pytest.approx(0.0)
        # colors
        assert vals[6] == pytest.approx(0.1, abs=1e-6)
        assert vals[7] == pytest.approx(0.2, abs=1e-6)
        assert vals[8] == pytest.approx(0.3, abs=1e-6)
        # opacity
        assert vals[9] == pytest.approx(0.75)
        # scales
        assert vals[10] == pytest.approx(-1.0)
        assert vals[11] == pytest.approx(-2.0)
        assert vals[12] == pytest.approx(-3.0)
        # rotation quaternion
        assert vals[13] == pytest.approx(1.0)
        assert vals[14] == pytest.approx(0.0)
        assert vals[15] == pytest.approx(0.0)
        assert vals[16] == pytest.approx(0.0)

    def test_multi_point_ordering(self):
        """Points must be serialized in order: point 0 first, then point 1, etc."""
        means = np.array([[1, 0, 0], [2, 0, 0], [3, 0, 0]], dtype=np.float32)
        colors = np.zeros((3, 3), dtype=np.float32)
        opacities = np.zeros(3, dtype=np.float32)
        scales = np.zeros((3, 3), dtype=np.float32)
        rotations = np.zeros((3, 4), dtype=np.float32)

        _, vals = parse_ply(export_ply(means, colors, opacities, scales, rotations))

        # x value of each point should match: index 0, 17, 34
        assert vals[0] == pytest.approx(1.0)
        assert vals[17] == pytest.approx(2.0)
        assert vals[34] == pytest.approx(3.0)

    def test_zero_points(self):
        """Zero points produces valid header with no binary data."""
        ply = export_ply(
            np.zeros((0, 3)), np.zeros((0, 3)),
            np.zeros(0), np.zeros((0, 3)), np.zeros((0, 4)),
        )
        assert b"element vertex 0" in ply
        header_end = ply.index(b"end_header\n") + len(b"end_header\n")
        assert len(ply[header_end:]) == 0

    def test_dtype_coercion_from_float64(self):
        """Float64 inputs should be silently converted to float32."""
        n = 3
        ply = export_ply(
            np.random.randn(n, 3).astype(np.float64),
            np.random.rand(n, 3).astype(np.float64),
            np.random.rand(n).astype(np.float64),
            np.random.randn(n, 3).astype(np.float64),
            np.random.randn(n, 4).astype(np.float64),
        )
        header_end = ply.index(b"end_header\n") + len(b"end_header\n")
        # 4 bytes per float, not 8
        assert len(ply[header_end:]) == n * 17 * 4

    def test_dtype_coercion_from_int(self):
        """Integer inputs should also work."""
        n = 2
        ply = export_ply(
            np.ones((n, 3), dtype=np.int32),
            np.ones((n, 3), dtype=np.int32),
            np.ones(n, dtype=np.int32),
            np.ones((n, 3), dtype=np.int32),
            np.ones((n, 4), dtype=np.int32),
        )
        header_end = ply.index(b"end_header\n") + len(b"end_header\n")
        assert len(ply[header_end:]) == n * 17 * 4

    def test_opacity_2d_input(self):
        """Opacities passed as (N, 1) should be reshaped to (N,)."""
        n = 4
        ply = export_ply(
            np.zeros((n, 3)), np.zeros((n, 3)),
            np.ones((n, 1)),  # (N, 1) instead of (N,)
            np.zeros((n, 3)), np.zeros((n, 4)),
        )
        header_end = ply.index(b"end_header\n") + len(b"end_header\n")
        assert len(ply[header_end:]) == n * 17 * 4

    def test_large_values(self):
        """Very large/small float values should survive roundtrip."""
        means = np.array([[1e10, -1e10, 1e-10]], dtype=np.float32)
        colors = np.zeros((1, 3), dtype=np.float32)
        opacities = np.zeros(1, dtype=np.float32)
        scales = np.zeros((1, 3), dtype=np.float32)
        rotations = np.array([[1, 0, 0, 0]], dtype=np.float32)

        _, vals = parse_ply(export_ply(means, colors, opacities, scales, rotations))
        assert vals[0] == pytest.approx(1e10, rel=1e-6)
        assert vals[1] == pytest.approx(-1e10, rel=1e-6)
        assert vals[2] == pytest.approx(1e-10, abs=1e-15)

    def test_output_is_bytes(self):
        """Return type must be bytes."""
        result = export_ply(
            np.zeros((1, 3)), np.zeros((1, 3)),
            np.zeros(1), np.zeros((1, 3)), np.zeros((1, 4)),
        )
        assert isinstance(result, bytes)


# =============================================================================
# Camera Pose Tests
# =============================================================================

class TestCameraPoses:
    """Tests for generate_camera_poses."""

    def test_intrinsics_shape(self):
        intrinsics, _ = generate_camera_poses(2, 2, 256)
        assert intrinsics.shape == (3, 3)

    def test_extrinsics_shape(self):
        _, extrinsics = generate_camera_poses(2, 2, 256)
        assert extrinsics.shape == (4, 4)

    def test_intrinsics_dtype(self):
        intrinsics, _ = generate_camera_poses(1, 1, 64)
        assert intrinsics.dtype == np.float64

    def test_extrinsics_dtype(self):
        _, extrinsics = generate_camera_poses(1, 1, 64)
        assert extrinsics.dtype == np.float64

    def test_intrinsics_principal_point_centered(self):
        """Principal point (cx, cy) should be at 0.5 in normalized coords."""
        intrinsics, _ = generate_camera_poses(2, 3, 128)
        assert intrinsics[0, 2] == pytest.approx(0.5)
        assert intrinsics[1, 2] == pytest.approx(0.5)

    def test_intrinsics_bottom_row(self):
        """Bottom row of intrinsics must be [0, 0, 1]."""
        intrinsics, _ = generate_camera_poses(3, 2, 100)
        np.testing.assert_array_almost_equal(intrinsics[2, :], [0, 0, 1])

    def test_intrinsics_zero_skew(self):
        """Skew coefficient (K[0,1]) must be zero."""
        intrinsics, _ = generate_camera_poses(2, 2, 256)
        assert intrinsics[0, 1] == pytest.approx(0.0)

    def test_intrinsics_positive_focal_lengths(self):
        """Focal lengths (K[0,0] and K[1,1]) must be positive."""
        intrinsics, _ = generate_camera_poses(1, 1, 64)
        assert intrinsics[0, 0] > 0
        assert intrinsics[1, 1] > 0

    def test_intrinsics_square_tiles_equal_focal(self):
        """For square total image, normalized fx should equal fy when tile is square."""
        # 2x2 grid of 100x100 tiles = 200x200 total (square)
        intrinsics, _ = generate_camera_poses(2, 2, 100)
        assert intrinsics[0, 0] == pytest.approx(intrinsics[1, 1])

    def test_intrinsics_non_square_tiles_different_focal(self):
        """Non-square total image should have different normalized fy."""
        # 1x2 grid of 100x100 tiles = 200w x 100h
        intrinsics, _ = generate_camera_poses(1, 2, 100)
        # fy_normalized = focal_px / total_height should differ from fx_normalized
        assert intrinsics[0, 0] != pytest.approx(intrinsics[1, 1])

    def test_extrinsics_last_row(self):
        """Last row of extrinsics must be [0, 0, 0, 1]."""
        _, extrinsics = generate_camera_poses(1, 1, 512)
        np.testing.assert_array_almost_equal(extrinsics[3, :], [0, 0, 0, 1])

    def test_rotation_is_orthogonal(self):
        """Rotation submatrix R must satisfy R @ R^T = I (proper rotation)."""
        _, extrinsics = generate_camera_poses(2, 2, 256, camera_angle_deg=45)
        R = extrinsics[:3, :3]
        np.testing.assert_array_almost_equal(R @ R.T, np.eye(3), decimal=10)

    def test_rotation_determinant_positive(self):
        """det(R) should be +1 (not a reflection)."""
        _, extrinsics = generate_camera_poses(3, 3, 128, camera_angle_deg=60)
        R = extrinsics[:3, :3]
        assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-10)

    def test_different_angles_produce_different_poses(self):
        """Different camera angles must produce different extrinsics."""
        _, ext1 = generate_camera_poses(2, 2, 256, camera_angle_deg=10)
        _, ext2 = generate_camera_poses(2, 2, 256, camera_angle_deg=80)
        assert not np.allclose(ext1, ext2)

    def test_90_degree_top_down(self):
        """At 90 degrees, camera should look straight down (R should rotate 90 deg around X)."""
        _, extrinsics = generate_camera_poses(1, 1, 100, camera_angle_deg=90)
        R = extrinsics[:3, :3]
        # At 90 deg: cos=0, sin=1 -> R = [[1,0,0],[0,0,-1],[0,1,0]]
        expected_R = np.array([
            [1, 0, 0],
            [0, 0, -1],
            [0, 1, 0],
        ], dtype=np.float64)
        np.testing.assert_array_almost_equal(R, expected_R, decimal=10)

    def test_angle_clamped_to_minimum_5(self):
        """Angles below 5 should be clamped to 5."""
        _, ext_zero = generate_camera_poses(1, 1, 100, camera_angle_deg=0)
        _, ext_five = generate_camera_poses(1, 1, 100, camera_angle_deg=5)
        np.testing.assert_array_almost_equal(ext_zero, ext_five)

    def test_negative_angle_clamped(self):
        """Negative angles should also be clamped to 5."""
        _, ext_neg = generate_camera_poses(1, 1, 100, camera_angle_deg=-10)
        _, ext_five = generate_camera_poses(1, 1, 100, camera_angle_deg=5)
        np.testing.assert_array_almost_equal(ext_neg, ext_five)

    def test_tile_height_defaults_to_tile_size(self):
        """When tile_height=0, it should default to tile_size (square tiles)."""
        i1, e1 = generate_camera_poses(2, 2, 128, tile_height=0)
        i2, e2 = generate_camera_poses(2, 2, 128, tile_height=128)
        np.testing.assert_array_almost_equal(i1, i2)
        np.testing.assert_array_almost_equal(e1, e2)

    def test_negative_tile_height_defaults(self):
        """Negative tile_height should also default to tile_size."""
        i1, e1 = generate_camera_poses(2, 2, 128, tile_height=-50)
        i2, e2 = generate_camera_poses(2, 2, 128, tile_height=128)
        np.testing.assert_array_almost_equal(i1, i2)
        np.testing.assert_array_almost_equal(e1, e2)

    def test_non_square_tiles(self):
        """Non-square tiles should produce different intrinsics than square tiles."""
        i_sq, _ = generate_camera_poses(2, 2, 128, tile_height=128)
        i_rect, _ = generate_camera_poses(2, 2, 128, tile_height=64)
        # fy should differ because total_height differs
        assert i_sq[1, 1] != pytest.approx(i_rect[1, 1])

    def test_translation_negative_y_and_z(self):
        """Camera should be positioned with negative y and z (above and behind scene)."""
        _, extrinsics = generate_camera_poses(2, 2, 256, camera_angle_deg=45)
        t = extrinsics[:3, 3]
        assert t[0] == pytest.approx(0.0)  # centered in x
        assert t[1] < 0  # above (OpenCV: y-down, so negative = up)
        assert t[2] < 0  # behind

    def test_distance_scales_with_scene_size(self):
        """Larger scenes should place the camera further away."""
        _, ext_small = generate_camera_poses(1, 1, 100, camera_angle_deg=45)
        _, ext_large = generate_camera_poses(1, 1, 400, camera_angle_deg=45)
        dist_small = np.linalg.norm(ext_small[:3, 3])
        dist_large = np.linalg.norm(ext_large[:3, 3])
        assert dist_large > dist_small


# =============================================================================
# DepthSplatWrapper Fallback Path Tests
# =============================================================================

class TestGenerateFromDepth:
    """Tests for DepthSplatWrapper._generate_from_depth (no neural model)."""

    def _make_inputs(self, h=64, w=64, depth_val=0.5, color=(128, 200, 50)):
        """Create standard test inputs."""
        image = np.full((h, w, 3), color, dtype=np.uint8)
        depth = np.full((h, w), depth_val, dtype=np.float32)
        intrinsics, extrinsics = generate_camera_poses(1, 1, w, tile_height=h)
        return image, depth, intrinsics, extrinsics

    def test_output_keys(self):
        """Output dict must contain all 5 required keys."""
        wrapper = make_splat_wrapper_fallback()
        image, depth, K, E = self._make_inputs()
        result = wrapper.generate_splat(image, depth, K, E)
        assert set(result.keys()) == {"means", "colors", "opacities", "scales", "rotations"}

    def test_output_shapes_consistent(self):
        """All arrays must have the same number of points (first dimension)."""
        wrapper = make_splat_wrapper_fallback()
        image, depth, K, E = self._make_inputs()
        result = wrapper.generate_splat(image, depth, K, E)
        n = result["means"].shape[0]
        assert n > 0
        assert result["means"].shape == (n, 3)
        assert result["colors"].shape == (n, 3)
        assert result["opacities"].shape == (n,)
        assert result["scales"].shape == (n, 3)
        assert result["rotations"].shape == (n, 4)

    def test_output_dtypes(self):
        """All outputs should be float32."""
        wrapper = make_splat_wrapper_fallback()
        image, depth, K, E = self._make_inputs()
        result = wrapper.generate_splat(image, depth, K, E)
        for key in result:
            assert result[key].dtype == np.float32, f"{key} has wrong dtype"

    def test_colors_normalized_to_01(self):
        """Colors should be in [0, 1] range (normalized from uint8)."""
        wrapper = make_splat_wrapper_fallback()
        image, depth, K, E = self._make_inputs(color=(255, 0, 128))
        result = wrapper.generate_splat(image, depth, K, E)
        assert result["colors"].min() >= 0.0
        assert result["colors"].max() <= 1.0

    def test_colors_reflect_input_image(self):
        """Output colors should match the input pixel colors."""
        wrapper = make_splat_wrapper_fallback()
        image, depth, K, E = self._make_inputs(h=32, w=32, color=(255, 0, 128))
        result = wrapper.generate_splat(image, depth, K, E)
        # All points should have the same color since the image is uniform
        expected = np.array([255 / 255.0, 0 / 255.0, 128 / 255.0], dtype=np.float32)
        np.testing.assert_array_almost_equal(result["colors"][0], expected, decimal=5)
        # Check they're all the same
        assert np.allclose(result["colors"], result["colors"][0])

    def test_rotations_are_identity_quaternion(self):
        """All rotations should be identity quaternion [1, 0, 0, 0]."""
        wrapper = make_splat_wrapper_fallback()
        image, depth, K, E = self._make_inputs()
        result = wrapper.generate_splat(image, depth, K, E)
        expected = np.array([1, 0, 0, 0], dtype=np.float32)
        for i in range(result["rotations"].shape[0]):
            np.testing.assert_array_almost_equal(result["rotations"][i], expected)

    def test_opacities_uniform(self):
        """All opacities should be the same value (2.0 logit)."""
        wrapper = make_splat_wrapper_fallback()
        image, depth, K, E = self._make_inputs()
        result = wrapper.generate_splat(image, depth, K, E)
        assert np.allclose(result["opacities"], 2.0)

    def test_scales_uniform(self):
        """All scales should be the same value (uniform spacing)."""
        wrapper = make_splat_wrapper_fallback()
        image, depth, K, E = self._make_inputs()
        result = wrapper.generate_splat(image, depth, K, E)
        # All scale values should be identical
        assert np.allclose(result["scales"], result["scales"][0])

    def test_zero_depth_returns_dummy_point(self):
        """All-zero depth should return a single dummy point."""
        wrapper = make_splat_wrapper_fallback()
        image = np.full((32, 32, 3), 128, dtype=np.uint8)
        depth = np.zeros((32, 32), dtype=np.float32)
        K, E = generate_camera_poses(1, 1, 32)
        result = wrapper.generate_splat(image, depth, K, E)
        assert result["means"].shape == (1, 3)
        assert result["colors"].shape == (1, 3)

    def test_near_zero_depth_returns_dummy(self):
        """Depth values <= 0.01 should be filtered out."""
        wrapper = make_splat_wrapper_fallback()
        image = np.full((32, 32, 3), 128, dtype=np.uint8)
        depth = np.full((32, 32), 0.005, dtype=np.float32)  # below threshold
        K, E = generate_camera_poses(1, 1, 32)
        result = wrapper.generate_splat(image, depth, K, E)
        assert result["means"].shape == (1, 3)  # dummy point

    def test_subsampling_limits_points(self):
        """Large images should be subsampled to limit point count."""
        wrapper = make_splat_wrapper_fallback()
        # 1000x1000 = 1M pixels, should subsample to ~100k
        image = np.full((1000, 1000, 3), 128, dtype=np.uint8)
        depth = np.full((1000, 1000), 0.5, dtype=np.float32)
        K, E = generate_camera_poses(1, 1, 1000)
        result = wrapper.generate_splat(image, depth, K, E)
        n = result["means"].shape[0]
        assert n <= 120_000  # step=int(sqrt(N/100k)) can overshoot slightly
        assert n > 0

    def test_small_image_no_subsampling(self):
        """Small images should use step=1 (no subsampling)."""
        wrapper = make_splat_wrapper_fallback()
        image = np.full((10, 10, 3), 128, dtype=np.uint8)
        depth = np.full((10, 10), 0.5, dtype=np.float32)
        K, E = generate_camera_poses(1, 1, 10)
        result = wrapper.generate_splat(image, depth, K, E)
        # 10x10 = 100 pixels, all valid depth => 100 points
        assert result["means"].shape[0] == 100

    def test_identity_extrinsics_world_equals_camera(self):
        """With identity extrinsics, world coords should equal camera coords."""
        wrapper = make_splat_wrapper_fallback()
        image = np.full((10, 10, 3), 128, dtype=np.uint8)
        depth = np.full((10, 10), 0.5, dtype=np.float32)
        K = np.array([
            [1.0, 0.0, 0.5],
            [0.0, 1.0, 0.5],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        E = np.eye(4, dtype=np.float64)
        result = wrapper.generate_splat(image, depth, K, E)
        # With identity R and zero t, world = camera coords
        # z_cam = depth * depth_scale = 0.5 * 5.0 = 2.5
        assert result["means"].shape[0] == 100
        assert np.all(result["means"][:, 2] > 0)  # z should be positive

    def test_partial_zero_depth(self):
        """Mix of zero and non-zero depth should only produce points for valid pixels."""
        wrapper = make_splat_wrapper_fallback()
        image = np.full((10, 10, 3), 128, dtype=np.uint8)
        depth = np.zeros((10, 10), dtype=np.float32)
        depth[5:, :] = 0.5  # bottom half has valid depth
        K, E = generate_camera_poses(1, 1, 10)
        result = wrapper.generate_splat(image, depth, K, E)
        # 50 valid pixels (bottom half)
        assert result["means"].shape[0] == 50

    def test_generate_splat_dispatches_to_fallback(self):
        """generate_splat should use fallback when model is None."""
        wrapper = make_splat_wrapper_fallback()
        assert wrapper.model is None
        image, depth, K, E = self._make_inputs(h=16, w=16)
        result = wrapper.generate_splat(image, depth, K, E)
        assert result["means"].shape[0] > 0

    def test_means_are_finite(self):
        """All mean positions should be finite (no NaN or inf)."""
        wrapper = make_splat_wrapper_fallback()
        image, depth, K, E = self._make_inputs()
        result = wrapper.generate_splat(image, depth, K, E)
        assert np.all(np.isfinite(result["means"]))

    def test_scales_are_finite(self):
        """All scale values should be finite."""
        wrapper = make_splat_wrapper_fallback()
        image, depth, K, E = self._make_inputs()
        result = wrapper.generate_splat(image, depth, K, E)
        assert np.all(np.isfinite(result["scales"]))


# =============================================================================
# DepthSplatWrapper Load / Lifecycle Tests
# =============================================================================

class TestDepthSplatWrapperLifecycle:
    """Tests for wrapper initialization and load behavior."""

    def test_initial_state(self):
        w = DepthSplatWrapper()
        assert w.model is None
        assert w.device is None

    def test_load_without_depthsplat_falls_back(self):
        """When depthsplat is not installed, load() should set model=None (fallback)."""
        w = DepthSplatWrapper()
        # depthsplat is not installed in test environment
        w.load()
        # model should be None (fallback), not an error
        assert w.model is None

    def test_wrapper_usable_after_failed_load(self):
        """Wrapper should still be usable (via fallback) after load fails."""
        w = DepthSplatWrapper()
        w.load()  # will fail to find depthsplat
        image = np.full((32, 32, 3), 128, dtype=np.uint8)
        depth = np.full((32, 32), 0.5, dtype=np.float32)
        K, E = generate_camera_poses(1, 1, 32)
        result = w.generate_splat(image, depth, K, E)
        assert result["means"].shape[0] > 0


# =============================================================================
# End-to-End Integration: export_ply(generate_from_depth(...))
# =============================================================================

class TestFallbackToPlyIntegration:
    """Test the full pipeline: image+depth -> fallback -> PLY bytes."""

    def test_roundtrip_produces_valid_ply(self):
        """Full pipeline should produce a parseable PLY with correct point count."""
        wrapper = make_splat_wrapper_fallback()
        image = np.full((20, 20, 3), 100, dtype=np.uint8)
        depth = np.full((20, 20), 0.5, dtype=np.float32)
        K, E = generate_camera_poses(1, 1, 20)
        gaussians = wrapper.generate_splat(image, depth, K, E)
        ply = export_ply(**gaussians)

        header, vals = parse_ply(ply)
        n = gaussians["means"].shape[0]
        assert f"element vertex {n}" in header
        assert len(vals) == n * 17

    def test_base64_roundtrip(self):
        """PLY should survive base64 encode/decode (as the endpoint does)."""
        wrapper = make_splat_wrapper_fallback()
        image = np.full((16, 16, 3), 200, dtype=np.uint8)
        depth = np.full((16, 16), 0.8, dtype=np.float32)
        K, E = generate_camera_poses(1, 1, 16)
        gaussians = wrapper.generate_splat(image, depth, K, E)
        ply = export_ply(**gaussians)

        encoded = base64.b64encode(ply).decode("utf-8")
        decoded = base64.b64decode(encoded)
        assert decoded == ply

    def test_gradient_depth_produces_varying_z(self):
        """Gradient depth map should produce points with varying z coordinates."""
        wrapper = make_splat_wrapper_fallback()
        image = np.full((32, 32, 3), 128, dtype=np.uint8)
        depth = np.tile(
            np.linspace(0.1, 1.0, 32, dtype=np.float32).reshape(-1, 1),
            (1, 32),
        )
        K, E = generate_camera_poses(1, 1, 32)
        # Use identity extrinsics so z_world = z_cam
        E = np.eye(4, dtype=np.float64)
        gaussians = wrapper.generate_splat(image, depth, K, E)

        z_values = gaussians["means"][:, 2]
        assert z_values.max() > z_values.min()  # z varies


# =============================================================================
# /splat Endpoint Validation Tests (FastAPI TestClient)
# =============================================================================

class TestSplatEndpointValidation:
    """Test request validation for the /splat endpoint."""

    @pytest.fixture
    def client(self):
        from fastapi.testclient import TestClient
        from server import app
        return TestClient(app)

    def test_empty_tiles(self, client):
        resp = client.post("/splat", json={"tiles": []})
        assert resp.status_code == 400
        body = resp.json()
        assert body["code"] == "INVALID_PARAMETERS"
        assert "No tiles" in body["message"]

    def test_too_many_tiles(self, client):
        tile_data = make_tile_b64()
        depth_data = make_depth_b64()
        tiles = [
            {"data": tile_data, "depth": depth_data, "row": i // 6, "col": i % 6}
            for i in range(26)
        ]
        resp = client.post("/splat", json={"tiles": tiles})
        assert resp.status_code == 400
        assert "Too many tiles" in resp.json()["message"]

    def test_exactly_25_tiles_accepted(self, client):
        """25 tiles (the limit) should pass validation (may fail later at model load)."""
        tile_data = make_tile_b64(32, 32)
        depth_data = make_depth_b64(32, 32)
        tiles = [
            {"data": tile_data, "depth": depth_data, "row": i // 5, "col": i % 5}
            for i in range(25)
        ]
        resp = client.post("/splat", json={"tiles": tiles})
        # Should not be "Too many tiles" — may fail at model load (503) which is fine
        assert resp.status_code != 400 or "Too many" not in resp.json().get("message", "")

    def test_unsupported_format(self, client):
        tile_data = make_tile_b64()
        depth_data = make_depth_b64()
        resp = client.post("/splat", json={
            "tiles": [{"data": tile_data, "depth": depth_data, "row": 0, "col": 0}],
            "output_format": "obj",
        })
        assert resp.status_code == 400
        assert "Unsupported output format" in resp.json()["message"]

    def test_ply_format_accepted(self, client):
        """Explicit output_format='ply' should not trigger format error."""
        tile_data = make_tile_b64()
        depth_data = make_depth_b64()
        resp = client.post("/splat", json={
            "tiles": [{"data": tile_data, "depth": depth_data, "row": 0, "col": 0}],
            "output_format": "ply",
        })
        # Should pass format validation (may fail at model load)
        if resp.status_code == 400:
            assert "Unsupported output format" not in resp.json()["message"]

    def test_duplicate_positions(self, client):
        tile_data = make_tile_b64()
        depth_data = make_depth_b64()
        resp = client.post("/splat", json={
            "tiles": [
                {"data": tile_data, "depth": depth_data, "row": 0, "col": 0},
                {"data": tile_data, "depth": depth_data, "row": 0, "col": 0},
            ]
        })
        assert resp.status_code == 400
        assert "Duplicate" in resp.json()["message"]

    def test_negative_row(self, client):
        tile_data = make_tile_b64()
        depth_data = make_depth_b64()
        resp = client.post("/splat", json={
            "tiles": [
                {"data": tile_data, "depth": depth_data, "row": -1, "col": 0},
            ]
        })
        assert resp.status_code == 400
        assert "Invalid tile position" in resp.json()["message"]

    def test_negative_col(self, client):
        tile_data = make_tile_b64()
        depth_data = make_depth_b64()
        resp = client.post("/splat", json={
            "tiles": [
                {"data": tile_data, "depth": depth_data, "row": 0, "col": -1},
            ]
        })
        assert resp.status_code == 400
        assert "Invalid tile position" in resp.json()["message"]

    def test_incomplete_grid_missing_one(self, client):
        """A 2x2 grid missing one tile should be rejected."""
        tile_data = make_tile_b64()
        depth_data = make_depth_b64()
        resp = client.post("/splat", json={
            "tiles": [
                {"data": tile_data, "depth": depth_data, "row": 0, "col": 0},
                {"data": tile_data, "depth": depth_data, "row": 0, "col": 1},
                {"data": tile_data, "depth": depth_data, "row": 1, "col": 1},
                # Missing (1, 0)
            ]
        })
        assert resp.status_code == 400
        assert "Incomplete grid" in resp.json()["message"]

    def test_sparse_grid_rejected(self, client):
        """Non-contiguous grid positions should be rejected."""
        tile_data = make_tile_b64()
        depth_data = make_depth_b64()
        resp = client.post("/splat", json={
            "tiles": [
                {"data": tile_data, "depth": depth_data, "row": 0, "col": 0},
                {"data": tile_data, "depth": depth_data, "row": 3, "col": 3},
            ]
        })
        assert resp.status_code == 400
        assert "Incomplete grid" in resp.json()["message"]

    def test_invalid_base64_rgb(self, client):
        depth_data = make_depth_b64()
        resp = client.post("/splat", json={
            "tiles": [
                {"data": "!!!not-base64!!!", "depth": depth_data, "row": 0, "col": 0},
            ]
        })
        assert resp.status_code == 400

    def test_invalid_base64_depth(self, client):
        tile_data = make_tile_b64()
        resp = client.post("/splat", json={
            "tiles": [
                {"data": tile_data, "depth": "!!!not-base64!!!", "row": 0, "col": 0},
            ]
        })
        assert resp.status_code == 400

    def test_valid_base64_but_not_image(self, client):
        """Valid base64 that isn't an image should be rejected."""
        depth_data = make_depth_b64()
        not_an_image = base64.b64encode(b"hello world this is not an image").decode()
        resp = client.post("/splat", json={
            "tiles": [
                {"data": not_an_image, "depth": depth_data, "row": 0, "col": 0},
            ]
        })
        assert resp.status_code == 400

    def test_different_rgb_tile_sizes(self, client):
        """RGB tiles of different sizes should be rejected."""
        depth64 = make_depth_b64(64, 64)
        resp = client.post("/splat", json={
            "tiles": [
                {"data": make_tile_b64(64, 64), "depth": depth64, "row": 0, "col": 0},
                {"data": make_tile_b64(128, 128), "depth": make_depth_b64(128, 128), "row": 0, "col": 1},
            ]
        })
        assert resp.status_code == 400
        assert "different sizes" in resp.json()["message"]

    def test_mismatched_depth_and_rgb_size(self, client):
        """Depth tile size different from RGB tile should be rejected."""
        tile_data = make_tile_b64(64, 64)
        depth_data = make_depth_b64(32, 32)  # wrong size
        resp = client.post("/splat", json={
            "tiles": [
                {"data": tile_data, "depth": depth_data, "row": 0, "col": 0},
            ]
        })
        assert resp.status_code == 400
        assert "doesn't match" in resp.json()["message"]

    def test_camera_angle_below_minimum(self, client):
        """camera_angle < 5 should be rejected by Pydantic validation."""
        tile_data = make_tile_b64()
        depth_data = make_depth_b64()
        resp = client.post("/splat", json={
            "tiles": [{"data": tile_data, "depth": depth_data, "row": 0, "col": 0}],
            "camera_angle": 2.0,
        })
        assert resp.status_code == 422  # Pydantic validation error

    def test_camera_angle_above_maximum(self, client):
        """camera_angle > 90 should be rejected by Pydantic validation."""
        tile_data = make_tile_b64()
        depth_data = make_depth_b64()
        resp = client.post("/splat", json={
            "tiles": [{"data": tile_data, "depth": depth_data, "row": 0, "col": 0}],
            "camera_angle": 95.0,
        })
        assert resp.status_code == 422

    def test_missing_required_tile_fields(self, client):
        """Tile missing 'depth' field should be rejected by Pydantic."""
        tile_data = make_tile_b64()
        resp = client.post("/splat", json={
            "tiles": [{"data": tile_data, "row": 0, "col": 0}],
        })
        assert resp.status_code == 422

    def test_error_response_structure(self, client):
        """Error responses should have the standard agent-friendly structure."""
        resp = client.post("/splat", json={"tiles": []})
        body = resp.json()
        assert "error" in body
        assert "code" in body
        assert "message" in body
        assert "suggestion" in body
        assert body["error"] is True


# =============================================================================
# /splat Endpoint Success Tests (with mocked splat model)
# =============================================================================

class TestSplatEndpointSuccess:
    """Test successful /splat requests with a mocked DepthSplatWrapper."""

    @pytest.fixture
    def client(self):
        """Create test client with mocked splat model."""
        from fastapi.testclient import TestClient
        import server

        # Create a real wrapper that uses the fallback path
        mock_wrapper = make_splat_wrapper_fallback()

        # Patch the server's get_loaded_splat_model to return our wrapper
        original = server.get_loaded_splat_model
        server.get_loaded_splat_model = lambda: mock_wrapper
        # Also set the global so health check works
        server.splat_model = mock_wrapper

        client = TestClient(server.app)
        yield client

        # Restore
        server.get_loaded_splat_model = original
        server.splat_model = None

    def test_single_tile_success(self, client):
        """Single tile should produce a valid response."""
        tile_data = make_tile_b64(64, 64, (200, 100, 50))
        depth_data = make_depth_b64(64, 64, 128)
        resp = client.post("/splat", json={
            "tiles": [{"data": tile_data, "depth": depth_data, "row": 0, "col": 0}],
        })
        assert resp.status_code == 200
        body = resp.json()
        assert "splat_ply" in body
        assert body["point_count"] > 0
        assert body["format"] == "ply"
        assert body["generation_time_ms"] > 0

    def test_response_ply_is_valid_base64(self, client):
        """splat_ply field should be valid base64 that decodes to valid PLY."""
        tile_data = make_tile_b64(32, 32)
        depth_data = make_depth_b64(32, 32, 200)
        resp = client.post("/splat", json={
            "tiles": [{"data": tile_data, "depth": depth_data, "row": 0, "col": 0}],
        })
        assert resp.status_code == 200
        ply_bytes = base64.b64decode(resp.json()["splat_ply"])
        header, vals = parse_ply(ply_bytes)
        assert "ply" in header
        n = resp.json()["point_count"]
        assert len(vals) == n * 17

    def test_2x2_grid_success(self, client):
        """2x2 grid should stitch and produce more points than a single tile."""
        tile = make_tile_b64(32, 32)
        depth = make_depth_b64(32, 32, 128)
        resp_1x1 = client.post("/splat", json={
            "tiles": [{"data": tile, "depth": depth, "row": 0, "col": 0}],
        })
        resp_2x2 = client.post("/splat", json={
            "tiles": [
                {"data": tile, "depth": depth, "row": 0, "col": 0},
                {"data": tile, "depth": depth, "row": 0, "col": 1},
                {"data": tile, "depth": depth, "row": 1, "col": 0},
                {"data": tile, "depth": depth, "row": 1, "col": 1},
            ],
        })
        assert resp_1x1.status_code == 200
        assert resp_2x2.status_code == 200
        # 2x2 has 4x the area, should have ~4x the points
        assert resp_2x2.json()["point_count"] > resp_1x1.json()["point_count"]

    def test_custom_camera_angle(self, client):
        """Custom camera_angle should be accepted."""
        tile = make_tile_b64(32, 32)
        depth = make_depth_b64(32, 32, 128)
        resp = client.post("/splat", json={
            "tiles": [{"data": tile, "depth": depth, "row": 0, "col": 0}],
            "camera_angle": 90.0,
        })
        assert resp.status_code == 200

    def test_non_square_tiles_success(self, client):
        """Non-square tiles (e.g. 64x32) should work."""
        tile = make_tile_b64(64, 32)
        depth = make_depth_b64(64, 32, 128)
        resp = client.post("/splat", json={
            "tiles": [{"data": tile, "depth": depth, "row": 0, "col": 0}],
        })
        assert resp.status_code == 200
        assert resp.json()["point_count"] > 0

    def test_3x1_grid_success(self, client):
        """Non-square grid (3 cols, 1 row) should work."""
        tile = make_tile_b64(32, 32)
        depth = make_depth_b64(32, 32, 128)
        resp = client.post("/splat", json={
            "tiles": [
                {"data": tile, "depth": depth, "row": 0, "col": 0},
                {"data": tile, "depth": depth, "row": 0, "col": 1},
                {"data": tile, "depth": depth, "row": 0, "col": 2},
            ],
        })
        assert resp.status_code == 200

    def test_zero_depth_tiles_still_succeed(self, client):
        """Tiles with all-zero depth should still return a response (dummy point)."""
        tile = make_tile_b64(32, 32)
        depth = make_depth_b64(32, 32, 0)  # value=0
        resp = client.post("/splat", json={
            "tiles": [{"data": tile, "depth": depth, "row": 0, "col": 0}],
        })
        assert resp.status_code == 200
        assert resp.json()["point_count"] >= 1

    def test_gradient_depth_tiles(self, client):
        """Gradient depth should produce valid output."""
        tile = make_tile_b64(64, 64)
        depth = make_gradient_depth_b64(64, 64)
        resp = client.post("/splat", json={
            "tiles": [{"data": tile, "depth": depth, "row": 0, "col": 0}],
        })
        assert resp.status_code == 200
        assert resp.json()["point_count"] > 0

    def test_jpeg_tile_accepted(self, client):
        """JPEG-encoded tiles should also be accepted."""
        img = Image.new("RGB", (32, 32), (100, 150, 200))
        buf = BytesIO()
        img.save(buf, format="JPEG")
        tile_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        depth = make_depth_b64(32, 32, 128)
        resp = client.post("/splat", json={
            "tiles": [{"data": tile_b64, "depth": depth, "row": 0, "col": 0}],
        })
        assert resp.status_code == 200


# =============================================================================
# /health Endpoint — Splat Model Status
# =============================================================================

class TestHealthSplatStatus:
    """Test that /health reports splat model status correctly."""

    @pytest.fixture
    def client(self):
        from fastapi.testclient import TestClient
        import server
        yield TestClient(server.app), server

    def test_health_includes_splat_fields(self, client):
        test_client, _ = client
        resp = test_client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert "splat_model_name" in body
        assert "splat_model_status" in body
        assert body["splat_model_name"] == "depthsplat"

    def test_health_splat_not_loaded(self, client):
        test_client, server = client
        original = server.splat_model
        server.splat_model = None
        server.splat_model_error = None
        try:
            resp = test_client.get("/health")
            assert resp.json()["splat_model_status"] == "not_loaded"
        finally:
            server.splat_model = original

    def test_health_splat_loaded(self, client):
        test_client, server = client
        original = server.splat_model
        server.splat_model = make_splat_wrapper_fallback()
        server.splat_model_error = None
        try:
            resp = test_client.get("/health")
            assert resp.json()["splat_model_status"] == "loaded"
        finally:
            server.splat_model = original

    def test_health_splat_error(self, client):
        test_client, server = client
        original_model = server.splat_model
        original_err = server.splat_model_error
        server.splat_model = None
        server.splat_model_error = RuntimeError("OOM")
        try:
            resp = test_client.get("/health")
            assert "error" in resp.json()["splat_model_status"]
            assert "OOM" in resp.json()["splat_model_status"]
        finally:
            server.splat_model = original_model
            server.splat_model_error = original_err

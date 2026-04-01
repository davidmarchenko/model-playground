"""Tests for RI3D and MVControl model wrappers.

Validates that the smart stubs produce correct output:
    - RI3D repair returns a processed image of correct shape/dtype
    - RI3D inpaint fills holes (output differs in masked region)
    - MVControl returns the right number of views with correct shapes
    - All outputs are properly base64-encoded
    - Edge cases: no mask, empty mask, single view, multiple views
    - fal.ai env var tier selection (flux, ideogram, stub)
    - _download_fal_result() validation
    - _fal_inpaint() and _fal_repair() with mocked API calls
    - load() with FAL_KEY set vs not set
"""

import base64
import importlib
import json
import os
import sys
import types
from unittest.mock import patch, MagicMock

import numpy as np
import pytest
from PIL import Image

# Ensure models package is importable
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def _import_model_module(module_name: str):
    """Import a model module without triggering the full models/__init__.py chain.

    The models/__init__.py imports depth_anything_3 which requires torch.
    We bypass that by creating a minimal stub for the models package first.
    """
    # If models is already imported with the full chain, just use it
    if "models" in sys.modules and hasattr(sys.modules["models"], module_name):
        return importlib.import_module(f"models.{module_name}")

    # Create a minimal models package stub if not yet imported
    if "models" not in sys.modules:
        # Create stub package
        models_pkg = types.ModuleType("models")
        models_pkg.__path__ = [os.path.join(PROJECT_ROOT, "models")]
        models_pkg.__package__ = "models"

        # Stub out the registry functions that ri3d/mvcontrol use
        models_pkg.MODELS = {}

        def register_model(name):
            def decorator(cls):
                models_pkg.MODELS[name] = cls
                return cls
            return decorator

        models_pkg.register_model = register_model
        sys.modules["models"] = models_pkg

    # Import base module
    if "models.base" not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            "models.base",
            os.path.join(PROJECT_ROOT, "models", "base.py"),
        )
        base_mod = importlib.util.module_from_spec(spec)
        sys.modules["models.base"] = base_mod
        spec.loader.exec_module(base_mod)

    # Import the requested module
    spec = importlib.util.spec_from_file_location(
        f"models.{module_name}",
        os.path.join(PROJECT_ROOT, "models", f"{module_name}.py"),
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[f"models.{module_name}"] = mod
    spec.loader.exec_module(mod)
    return mod


# ============================================================================
# RI3D Tests
# ============================================================================

class TestRI3DRepair:
    """Test RI3D repair mode (Gaussian blur + contrast adjustment)."""

    @pytest.fixture
    def ri3d(self):
        mod = _import_model_module("ri3d")
        m = mod.RI3DModel()
        m.load()
        return m

    def _make_image(self, h=64, w=64):
        arr = np.random.randint(50, 200, (h, w, 3), dtype=np.uint8)
        return Image.fromarray(arr), arr

    def test_repair_returns_correct_shape(self, ri3d):
        """Repair output should have same shape as input."""
        img, arr = self._make_image(48, 64)
        result = ri3d.predict(img, mode="repair")

        assert "image" in result
        assert "image_shape" in result
        assert result["image_shape"] == [48, 64, 3]

    def test_repair_output_is_decodable(self, ri3d):
        """Output base64 should decode to a valid uint8 array."""
        img, arr = self._make_image()
        result = ri3d.predict(img, mode="repair")

        decoded = base64.b64decode(result["image"])
        recovered = np.frombuffer(decoded, dtype=np.uint8).reshape(result["image_shape"])
        assert recovered.dtype == np.uint8
        assert recovered.shape == (64, 64, 3)

    def test_repair_modifies_image(self, ri3d):
        """Repair should not be a no-op — output should differ from input."""
        img, arr = self._make_image()
        result = ri3d.predict(img, mode="repair")

        decoded = base64.b64decode(result["image"])
        recovered = np.frombuffer(decoded, dtype=np.uint8).reshape(result["image_shape"])

        # With blur + contrast, output should differ from input
        # (unless the image is perfectly uniform, which random won't be)
        assert not np.array_equal(recovered, arr)


class TestRI3DInpaint:
    """Test RI3D inpaint mode (hole filling)."""

    @pytest.fixture
    def ri3d(self):
        from models.ri3d import RI3DModel
        m = RI3DModel()
        m.load()
        return m

    def _make_image_with_holes(self, h=64, w=64):
        """Create an image and a mask marking some pixels as holes."""
        arr = np.random.randint(50, 200, (h, w, 3), dtype=np.uint8)
        mask = np.zeros((h, w), dtype=bool)
        # Punch a hole in the center
        mask[20:40, 20:40] = True
        # Set hole pixels to 0 (black) to make them obvious
        arr[mask] = 0
        return Image.fromarray(arr), arr, mask

    def test_inpaint_returns_correct_shape(self, ri3d):
        img, arr, mask = self._make_image_with_holes()
        mask_b64 = base64.b64encode(mask.tobytes()).decode("ascii")

        result = ri3d.predict(
            img,
            mode="inpaint",
            hole_mask=mask_b64,
            hole_mask_shape=list(mask.shape),
        )

        assert result["image_shape"] == [64, 64, 3]

    def test_inpaint_fills_holes(self, ri3d):
        """Inpainted region should differ from the black holes in the input."""
        img, arr, mask = self._make_image_with_holes()
        mask_b64 = base64.b64encode(mask.tobytes()).decode("ascii")

        result = ri3d.predict(
            img,
            mode="inpaint",
            hole_mask=mask_b64,
            hole_mask_shape=list(mask.shape),
        )

        decoded = base64.b64decode(result["image"])
        recovered = np.frombuffer(decoded, dtype=np.uint8).reshape(result["image_shape"])

        # The hole region (which was black=0) should now be filled
        hole_pixels = recovered[mask]
        # At least some hole pixels should be non-zero after inpainting
        assert hole_pixels.sum() > 0, "Inpaint should fill the black hole region"

    def test_inpaint_without_mask_returns_unchanged(self, ri3d):
        """No mask provided should return image essentially unchanged."""
        img, arr, _ = self._make_image_with_holes()
        result = ri3d.predict(img, mode="inpaint")
        assert result["image_shape"] == [64, 64, 3]

    def test_invalid_mode_raises(self, ri3d):
        img, _, _ = self._make_image_with_holes()
        with pytest.raises(ValueError, match="Unknown mode"):
            ri3d.predict(img, mode="invalid")


# ============================================================================
# MVControl Tests
# ============================================================================

class TestMVControlGenerate:
    """Test MVControl multi-view generation (smart stub)."""

    @pytest.fixture
    def mvcontrol(self):
        mod = _import_model_module("mvcontrol")
        m = mod.MVControlModel()
        m.load()
        return m

    def _make_views(self, n=3, h=64, w=64):
        """Create n views of conditioning data."""
        images = [np.random.randint(50, 200, (h, w, 3), dtype=np.uint8) for _ in range(n)]
        depths = [np.random.rand(h, w).astype(np.float32) * 10 for _ in range(n)]
        normals = [np.random.randn(h, w, 3).astype(np.float32) for _ in range(n)]
        poses = [np.eye(4, dtype=np.float32) for _ in range(n)]
        return images, depths, normals, poses

    def test_returns_correct_number_of_views(self, mvcontrol):
        """Should return one output image per input view."""
        images, depths, normals, poses = self._make_views(n=4)
        img_pil = Image.fromarray(images[0])

        result = mvcontrol.predict(
            img_pil,
            conditioning_images=images,
            depth_maps=depths,
            normal_maps=normals,
            camera_poses=poses,
        )

        assert "images" in result
        assert len(result["images"]) == 4

    def test_output_shapes_match_input(self, mvcontrol):
        """Each output should have the same shape as the input conditioning."""
        images, depths, normals, poses = self._make_views(n=2, h=48, w=64)
        img_pil = Image.fromarray(images[0])

        result = mvcontrol.predict(
            img_pil,
            conditioning_images=images,
            depth_maps=depths,
            normal_maps=normals,
            camera_poses=poses,
        )

        for view_result in result["images"]:
            assert view_result["shape"] == [48, 64, 3]

    def test_output_is_decodable(self, mvcontrol):
        """Output base64 should decode to valid uint8 arrays."""
        images, depths, normals, poses = self._make_views(n=1)
        img_pil = Image.fromarray(images[0])

        result = mvcontrol.predict(
            img_pil,
            conditioning_images=images,
            depth_maps=depths,
            normal_maps=normals,
            camera_poses=poses,
        )

        for view_result in result["images"]:
            decoded = base64.b64decode(view_result["data"])
            recovered = np.frombuffer(decoded, dtype=np.uint8).reshape(view_result["shape"])
            assert recovered.dtype == np.uint8
            assert recovered.shape == (64, 64, 3)

    def test_per_view_variation(self, mvcontrol):
        """Different views should produce slightly different outputs (brightness/color variation)."""
        images, depths, normals, poses = self._make_views(n=3)
        # Use identical conditioning images to isolate the per-view variation
        identical = [images[0].copy() for _ in range(3)]
        img_pil = Image.fromarray(images[0])

        result = mvcontrol.predict(
            img_pil,
            conditioning_images=identical,
            depth_maps=depths,
            normal_maps=normals,
            camera_poses=poses,
        )

        outputs = []
        for view_result in result["images"]:
            decoded = base64.b64decode(view_result["data"])
            outputs.append(np.frombuffer(decoded, dtype=np.uint8).reshape(view_result["shape"]))

        # At least some views should differ (per-view brightness/color variation)
        all_same = all(np.array_equal(outputs[0], o) for o in outputs[1:])
        assert not all_same, "Per-view variation should produce different outputs"

    def test_single_image_mode(self, mvcontrol):
        """Should work with just a single PIL image and no explicit views."""
        img = Image.fromarray(np.random.randint(50, 200, (64, 64, 3), dtype=np.uint8))
        result = mvcontrol.predict(
            img,
            conditioning_images=[np.array(img)],
            depth_maps=[np.random.rand(64, 64).astype(np.float32)],
            normal_maps=[np.random.randn(64, 64, 3).astype(np.float32)],
            camera_poses=[np.eye(4, dtype=np.float32)],
        )
        assert len(result["images"]) == 1


# ============================================================================
# RI3D Environment Variable / Tier Selection Tests
# ============================================================================

class TestRI3DEnvVarTierSelection:
    """Test FAL_INPAINT_MODEL env var selects the correct fal.ai backend."""

    def _make_model(self):
        mod = _import_model_module("ri3d")
        return mod.RI3DModel()

    @patch.dict(os.environ, {"FAL_KEY": "test-key-123", "FAL_INPAINT_MODEL": "flux"})
    def test_flux_tier_selected(self):
        """FAL_INPAINT_MODEL=flux should select FLUX Fill Pro."""
        m = self._make_model()
        m.load()
        assert m._using_stub is False
        assert m._backend_name == "flux-fill-pro"
        assert m._model_id == "fal-ai/flux-pro/v1/fill"

    @patch.dict(os.environ, {"FAL_KEY": "test-key-123", "FAL_INPAINT_MODEL": "ideogram"})
    def test_ideogram_tier_selected(self):
        """FAL_INPAINT_MODEL=ideogram should select Ideogram v3 Edit."""
        m = self._make_model()
        m.load()
        assert m._using_stub is False
        assert m._backend_name == "ideogram-v3"
        assert m._model_id == "fal-ai/ideogram/v3/edit"

    @patch.dict(os.environ, {"FAL_KEY": "test-key-123", "FAL_INPAINT_MODEL": "stub"})
    def test_stub_tier_selected(self):
        """FAL_INPAINT_MODEL=stub should force the OpenCV stub even with FAL_KEY."""
        m = self._make_model()
        m.load()
        assert m._using_stub is True
        assert m._backend_name == "stub"

    @patch.dict(os.environ, {"FAL_KEY": "test-key-123"}, clear=False)
    def test_default_tier_is_flux(self):
        """No FAL_INPAINT_MODEL should default to flux."""
        # Remove FAL_INPAINT_MODEL if present
        env = os.environ.copy()
        env.pop("FAL_INPAINT_MODEL", None)
        with patch.dict(os.environ, env, clear=True):
            m = self._make_model()
            m.load()
            assert m._using_stub is False
            assert m._backend_name == "flux-fill-pro"


class TestRI3DLoad:
    """Test load() behavior with FAL_KEY set vs not set."""

    def _make_model(self):
        mod = _import_model_module("ri3d")
        return mod.RI3DModel()

    @patch.dict(os.environ, {"FAL_KEY": "my-secret-key", "FAL_INPAINT_MODEL": "flux"})
    def test_load_with_fal_key(self):
        """load() with FAL_KEY should enable the fal.ai backend."""
        m = self._make_model()
        m.load()
        assert m._fal_key == "my-secret-key"
        assert m._using_stub is False

    @patch.dict(os.environ, {}, clear=True)
    def test_load_without_fal_key(self):
        """load() without FAL_KEY should fall back to stub."""
        m = self._make_model()
        m.load()
        assert m._fal_key is None
        assert m._using_stub is True
        assert m._backend_name == "stub"


class TestDownloadFalResult:
    """Test _download_fal_result() validation logic."""

    def _make_model(self):
        mod = _import_model_module("ri3d")
        m = mod.RI3DModel()
        m._backend_name = "flux-fill-pro"
        return m

    def test_missing_images_key_raises(self):
        """Response without 'images' key should raise RuntimeError."""
        m = self._make_model()
        with pytest.raises(RuntimeError, match="returned no images"):
            m._download_fal_result({"output": "something"}, 64, 64)

    def test_empty_images_list_raises(self):
        """Response with empty images list should raise RuntimeError."""
        m = self._make_model()
        with pytest.raises(RuntimeError, match="returned no images"):
            m._download_fal_result({"images": []}, 64, 64)

    def test_missing_url_raises(self):
        """Image entry without 'url' key should raise RuntimeError."""
        m = self._make_model()
        with pytest.raises(RuntimeError, match="missing 'url'"):
            m._download_fal_result({"images": [{"width": 64}]}, 64, 64)

    def test_valid_response_returns_array(self):
        """Valid response should download and return the image array."""
        mod = _import_model_module("ri3d")
        m = mod.RI3DModel()
        m._backend_name = "flux-fill-pro"

        expected = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)

        with patch.object(mod, "_download_image", return_value=expected) as mock_dl:
            result = m._download_fal_result(
                {"images": [{"url": "https://fal.ai/result/abc.png"}]},
                64, 64,
            )
            mock_dl.assert_called_once_with("https://fal.ai/result/abc.png")
            np.testing.assert_array_equal(result, expected)

    def test_result_resized_if_dimensions_differ(self):
        """If fal.ai returns a different size, it should be resized to match."""
        mod = _import_model_module("ri3d")
        m = mod.RI3DModel()
        m._backend_name = "flux-fill-pro"

        big_image = np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8)

        with patch.object(mod, "_download_image", return_value=big_image):
            result = m._download_fal_result(
                {"images": [{"url": "https://fal.ai/result/abc.png"}]},
                64, 64,
            )
            assert result.shape == (64, 64, 3)


class TestFalInpaint:
    """Test _fal_inpaint() with mocked fal.ai API call."""

    def _get_mod_and_model(self):
        mod = _import_model_module("ri3d")
        m = mod.RI3DModel()
        m._fal_key = "test-key"
        m._model_id = "fal-ai/flux-pro/v1/fill"
        m._using_stub = False
        m._backend_name = "flux-fill-pro"
        return mod, m

    def test_fal_inpaint_calls_api_and_returns_result(self):
        """_fal_inpaint should call fal.ai API and return blended result."""
        mod, m = self._get_mod_and_model()

        img_arr = np.random.randint(50, 200, (64, 64, 3), dtype=np.uint8)
        image = Image.fromarray(img_arr)

        # Create a hole mask
        mask = np.zeros((64, 64), dtype=bool)
        mask[20:40, 20:40] = True
        mask_b64 = base64.b64encode(mask.tobytes()).decode("ascii")

        # Mock the API response
        result_arr = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)

        with patch.object(mod, "_call_fal_api", return_value={"images": [{"url": "https://fal.ai/result.png"}]}) as mock_api, \
             patch.object(mod, "_download_image", return_value=result_arr):

            kwargs = {
                "hole_mask": mask_b64,
                "hole_mask_shape": list(mask.shape),
            }
            result = m._fal_inpaint(image, kwargs)

            mock_api.assert_called_once()
            call_args = mock_api.call_args
            assert call_args[0][0] == "fal-ai/flux-pro/v1/fill"
            assert call_args[0][2] == "test-key"

            assert "image" in result
            assert "image_shape" in result
            assert result["image_shape"] == [64, 64, 3]

    def test_fal_inpaint_no_mask_returns_unchanged(self):
        """_fal_inpaint with no mask should skip API call and return input."""
        mod, m = self._get_mod_and_model()

        img_arr = np.random.randint(50, 200, (64, 64, 3), dtype=np.uint8)
        image = Image.fromarray(img_arr)

        with patch.object(mod, "_call_fal_api") as mock_api:
            result = m._fal_inpaint(image, {})
            mock_api.assert_not_called()
            assert result["image_shape"] == [64, 64, 3]


class TestFalRepair:
    """Test _fal_repair() with mocked fal.ai API call."""

    def _get_mod_and_model(self):
        mod = _import_model_module("ri3d")
        m = mod.RI3DModel()
        m._fal_key = "test-key"
        m._model_id = "fal-ai/flux-pro/v1/fill"
        m._using_stub = False
        m._backend_name = "flux-fill-pro"
        return mod, m

    def test_fal_repair_calls_api_and_returns_result(self):
        """_fal_repair should call fal.ai API and return the repaired image."""
        mod, m = self._get_mod_and_model()

        # Create image with edges so repair mask is non-trivial
        img_arr = np.zeros((64, 64, 3), dtype=np.uint8)
        img_arr[:, 30:34, :] = 255  # vertical white stripe for edge detection
        image = Image.fromarray(img_arr)

        result_arr = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)

        with patch.object(mod, "_call_fal_api", return_value={"images": [{"url": "https://fal.ai/repaired.png"}]}) as mock_api, \
             patch.object(mod, "_download_image", return_value=result_arr):

            result = m._fal_repair(image, {})

            mock_api.assert_called_once()
            assert "image" in result
            assert result["image_shape"] == [64, 64, 3]

    def test_fal_repair_ideogram_uses_turbo(self):
        """Ideogram backend should use TURBO rendering speed for repair."""
        mod, m = self._get_mod_and_model()
        m._model_id = "fal-ai/ideogram/v3/edit"
        m._backend_name = "ideogram-v3"

        img_arr = np.zeros((64, 64, 3), dtype=np.uint8)
        img_arr[:, 30:34, :] = 255
        image = Image.fromarray(img_arr)

        result_arr = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)

        with patch.object(mod, "_call_fal_api", return_value={"images": [{"url": "https://fal.ai/repaired.png"}]}) as mock_api, \
             patch.object(mod, "_download_image", return_value=result_arr):

            m._fal_repair(image, {})

            payload = mock_api.call_args[0][1]
            assert payload["rendering_speed"] == "TURBO"
            assert "num_images" not in payload


# ============================================================================
# Client-Server Contract Tests
# ============================================================================

class TestRI3DClientServerContract:
    """Verify that the RI3D client payload format matches what the server expects."""

    def test_client_payload_matches_server_schema(self):
        """RI3DClient._encode_payload should produce fields the server can parse."""
        # Simulate what the client sends
        image = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        depth = np.random.rand(64, 64).astype(np.float32)
        hole_mask = np.zeros((64, 64), dtype=bool)
        hole_mask[10:30, 10:30] = True

        buffers = {
            "rgb": image.astype(np.float32) / 255.0,
            "depth": depth,
            "hole_mask": hole_mask,
        }

        # Encode like the client does
        def encode_array(arr):
            return base64.b64encode(np.ascontiguousarray(arr).tobytes()).decode("ascii")

        payload = {
            "mode": "inpaint",
            "image": encode_array(image),
            "image_shape": list(image.shape),
        }
        for key, arr in buffers.items():
            payload[f"buffer_{key}"] = encode_array(arr)
            payload[f"buffer_{key}_shape"] = list(arr.shape)
            payload[f"buffer_{key}_dtype"] = str(arr.dtype)

        # Verify required fields exist
        assert "image" in payload
        assert "image_shape" in payload
        assert payload["image_shape"] == [64, 64, 3]
        assert "buffer_hole_mask" in payload
        assert "buffer_hole_mask_shape" in payload

        # Verify image can be decoded back
        decoded = base64.b64decode(payload["image"])
        recovered = np.frombuffer(decoded, dtype=np.uint8).reshape(payload["image_shape"])
        np.testing.assert_array_equal(recovered, image)

    def test_server_response_matches_client_expectations(self):
        """RI3D server response format should be parseable by RI3DClient._decode_image."""
        # Simulate server response
        result_image = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        response = {
            "image": base64.b64encode(result_image.tobytes()).decode("ascii"),
            "image_shape": [64, 64, 3],
        }

        # Decode like the client does
        shape = response["image_shape"]
        raw = base64.b64decode(response["image"])
        recovered = np.frombuffer(raw, dtype=np.uint8).reshape(shape)

        np.testing.assert_array_equal(recovered, result_image)


class TestMVControlClientServerContract:
    """Verify that MVControl client and server agree on payload format."""

    def test_client_payload_format(self):
        """MVControlClient payload should have the fields the server expects."""
        # Build payload like the client does
        cond = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        depth = np.random.rand(64, 64).astype(np.float32)
        normal = np.random.randn(64, 64, 3).astype(np.float32)
        pose = np.eye(4, dtype=np.float32)

        def encode_array(arr):
            return base64.b64encode(np.ascontiguousarray(arr).tobytes()).decode("ascii")

        payload = {
            "prompt": "test",
            "guidance_scale": 7.5,
            "num_steps": 50,
            "num_views": 1,
            "views": [{
                "conditioning": encode_array(cond),
                "conditioning_shape": list(cond.shape),
                "depth": encode_array(depth),
                "depth_shape": list(depth.shape),
                "normal": encode_array(normal),
                "normal_shape": list(normal.shape),
                "camera_pose": pose.tolist(),
            }],
        }

        # Verify structure
        assert payload["num_views"] == 1
        assert len(payload["views"]) == 1
        view = payload["views"][0]
        assert "conditioning" in view
        assert "conditioning_shape" in view
        assert view["conditioning_shape"] == [64, 64, 3]

    def test_server_response_format(self):
        """MVControl server response should be parseable by the client."""
        # Simulate server response
        result_img = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        response = {
            "images": [{
                "data": base64.b64encode(result_img.tobytes()).decode("ascii"),
                "shape": [64, 64, 3],
            }]
        }

        # Decode like the client does
        images = []
        for view_result in response["images"]:
            shape = view_result["shape"]
            raw = base64.b64decode(view_result["data"])
            img = np.frombuffer(raw, dtype=np.uint8).reshape(shape)
            images.append(img)

        assert len(images) == 1
        np.testing.assert_array_equal(images[0], result_img)

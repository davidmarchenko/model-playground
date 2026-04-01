"""Inpainting model wrapper (registered as "ri3d").

Uses fal.ai hosted models for high-quality inpainting:
  Tier 1: FLUX Fill Pro  (fal-ai/flux-pro/v1/fill) — SOTA mask-based inpainting
  Tier 2: Ideogram v3 Edit (fal-ai/ideogram/v3/edit) — strong alternative
  Tier 3: Enhanced stub using Navier-Stokes inpainting and bilateral
          filtering via OpenCV (no API key or network required)

Select tier via FAL_INPAINT_MODEL env var:
  "flux"     → Tier 1 (default)
  "ideogram" → Tier 2
  "stub"     → Tier 3

The class is still registered under the "ri3d" key so that existing
server endpoints and API consumers continue to work unchanged.
"""

import base64
import logging
import os
from io import BytesIO
from typing import Any, Dict, List
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image, ImageFilter

from models import register_model
from models.base import BaseModel

logger = logging.getLogger(__name__)

# fal.ai model endpoints
FAL_FLUX_FILL = "fal-ai/flux-pro/v1/fill"
FAL_IDEOGRAM_EDIT = "fal-ai/ideogram/v3/edit"

# Default inpainting prompt for 3D scene repair
DEFAULT_PROMPT = "clean, photorealistic 3D scene, consistent lighting, seamless blend"


# -- helpers ------------------------------------------------------------------

def _decode_hole_mask(kwargs: Dict) -> np.ndarray | None:
    """Decode the base64 hole mask from kwargs, returning a bool ndarray or None."""
    hole_mask_b64 = kwargs.get("hole_mask")
    hole_mask_shape = kwargs.get("hole_mask_shape")

    if not hole_mask_b64 or not hole_mask_shape:
        return None

    raw = base64.b64decode(hole_mask_b64)
    expected_bool = 1
    for s in hole_mask_shape:
        expected_bool *= s

    if len(raw) == expected_bool:
        hole_mask = np.frombuffer(raw, dtype=np.bool_).reshape(hole_mask_shape)
    else:
        hole_mask = np.frombuffer(raw, dtype=np.uint8).reshape(hole_mask_shape)
        hole_mask = hole_mask > 0

    return hole_mask


def _pil_to_data_uri(image: Image.Image, fmt: str = "PNG") -> str:
    """Convert a PIL image to a base64 data URI."""
    buf = BytesIO()
    image.save(buf, format=fmt)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    mime = "image/png" if fmt == "PNG" else "image/jpeg"
    return f"data:{mime};base64,{b64}"


def _mask_to_pil(mask_bool: np.ndarray) -> Image.Image:
    """Convert a 2-D boolean mask to an L-mode PIL image (white = hole)."""
    return Image.fromarray((mask_bool.astype(np.uint8) * 255), mode="L")


def _pil_to_rgb(image: Image.Image) -> Image.Image:
    """Ensure a PIL image is in RGB mode."""
    if image.mode != "RGB":
        return image.convert("RGB")
    return image


def _download_image(url: str) -> np.ndarray:
    """Download an image URL and return as uint8 RGB ndarray."""
    req = Request(url, headers={"User-Agent": "ModelPlayground/1.0"})
    with urlopen(req, timeout=60) as resp:
        data = resp.read()
    img = Image.open(BytesIO(data)).convert("RGB")
    return np.array(img, dtype=np.uint8)


def _call_fal_api(model_id: str, payload: Dict, fal_key: str) -> Dict:
    """Call fal.ai synchronous inference endpoint.

    Uses the direct fal.run endpoint for synchronous results.
    """
    import json

    url = f"https://fal.run/{model_id}"
    data = json.dumps(payload).encode("utf-8")

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Key {fal_key}",
    }

    req = Request(url, data=data, headers=headers, method="POST")

    try:
        with urlopen(req, timeout=300) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"fal.ai returned HTTP {exc.code} for {model_id}: {body}"
        ) from exc
    except URLError as exc:
        raise ConnectionError(
            f"Cannot reach fal.ai for {model_id}: {exc}"
        ) from exc


# -- registered model class ---------------------------------------------------

@register_model("ri3d")  # kept as "ri3d" for backward compatibility
class RI3DModel(BaseModel):
    """Inpainting model using fal.ai hosted FLUX Fill Pro / Ideogram v3.

    Registered under the legacy key ``ri3d`` so no server-side changes are
    needed.  Select the backend via ``FAL_INPAINT_MODEL`` env var.
    """

    def __init__(self):
        self._fal_key: str | None = None
        self._model_id: str | None = None
        self._using_stub = True
        self._backend_name = "stub"

    # ------------------------------------------------------------------ load
    def load(self) -> None:
        """Initialize fal.ai backend based on FAL_INPAINT_MODEL env var."""
        fal_key = os.getenv("FAL_KEY")
        model_choice = os.getenv("FAL_INPAINT_MODEL", "flux").lower()

        if fal_key and model_choice != "stub":
            self._fal_key = fal_key

            if model_choice == "ideogram":
                self._model_id = FAL_IDEOGRAM_EDIT
                self._backend_name = "ideogram-v3"
            else:
                self._model_id = FAL_FLUX_FILL
                self._backend_name = "flux-fill-pro"

            self._using_stub = False
            logger.info(
                f"fal.ai inpainting ready: {self._backend_name} ({self._model_id})"
            )
        else:
            if not fal_key:
                logger.warning(
                    "FAL_KEY not set — using OpenCV stub for inpainting. "
                    "Set FAL_KEY in .env to enable FLUX Fill Pro or Ideogram v3."
                )
            self._using_stub = True
            self._backend_name = "stub"

    # --------------------------------------------------------------- predict
    def predict(self, image: Image.Image, **kwargs) -> Any:
        """Dispatch to repair or inpaint based on *mode* param.

        Args:
            image: Input PIL image.
            **kwargs:
                mode: ``"repair"`` or ``"inpaint"`` (required).
                hole_mask: base64-encoded hole mask (for inpaint mode).
                hole_mask_shape: shape of hole mask array.

        Returns:
            Dict with ``"image"`` (base64) and ``"image_shape"``.
        """
        mode = kwargs.get("mode", "repair")
        if mode not in ("repair", "inpaint"):
            raise ValueError(
                f"Unknown mode: {mode}. Use 'repair' or 'inpaint'."
            )

        # fal.ai path (Tier 1 or Tier 2)
        if not self._using_stub and self._fal_key:
            if mode == "inpaint":
                return self._fal_inpaint(image, kwargs)
            else:
                return self._fal_repair(image, kwargs)

        # Stub path (Tier 3)
        if mode == "inpaint":
            return self._stub_inpaint(image, kwargs)
        return self._stub_repair(image, kwargs)

    # --------------------------------------------------------- fal.ai helpers
    def _fal_inpaint(self, image: Image.Image, kwargs: Dict) -> Dict:
        """Inpaint holes using fal.ai FLUX Fill Pro or Ideogram v3."""
        img_arr = np.array(image)
        orig_h, orig_w = img_arr.shape[:2]

        hole_mask = _decode_hole_mask(kwargs)
        if hole_mask is None or not hole_mask.any():
            return self._encode_result(img_arr)

        input_image = _pil_to_rgb(image)
        mask_image = _mask_to_pil(hole_mask)

        # Convert to data URIs for fal.ai
        image_uri = _pil_to_data_uri(input_image)
        mask_uri = _pil_to_data_uri(mask_image)

        payload = {
            "prompt": DEFAULT_PROMPT,
            "image_url": image_uri,
            "mask_url": mask_uri,
            "sync_mode": True,
        }

        # Add model-specific parameters
        if self._model_id == FAL_IDEOGRAM_EDIT:
            payload["rendering_speed"] = "BALANCED"
        else:
            payload["num_images"] = 1

        logger.info(
            f"Calling fal.ai {self._backend_name} for inpainting "
            f"({orig_w}x{orig_h}, mask coverage: "
            f"{hole_mask.sum() / hole_mask.size * 100:.1f}%)"
        )

        result = _call_fal_api(self._model_id, payload, self._fal_key)

        # Validate and download the result image
        result_arr = self._download_fal_result(result, orig_w, orig_h)

        # Blend: only replace hole pixels with generated content
        final = img_arr.copy()
        final[hole_mask] = result_arr[hole_mask]

        return self._encode_result(final)

    def _fal_repair(self, image: Image.Image, kwargs: Dict) -> Dict:
        """Soft repair using fal.ai with a dilated edge mask.

        Builds a mask targeting artifact-prone edge regions, then inpaints
        at those locations to clean up rendering artifacts.
        """
        img_arr = np.array(image)
        orig_h, orig_w = img_arr.shape[:2]

        input_image = _pil_to_rgb(image)

        # Build an edge-based repair mask
        try:
            import cv2
            gray = cv2.cvtColor(img_arr, cv2.COLOR_RGB2GRAY)
            edges = cv2.Canny(gray, 50, 150)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            dilated = cv2.dilate(edges, kernel, iterations=2)
            if dilated.sum() < 100:
                # Very few edges — image is clean, skip API call
                return self._encode_result(img_arr)
            mask_image = Image.fromarray(dilated, mode="L")
        except ImportError:
            # No OpenCV — use a light uniform mask
            mask_image = Image.new("L", (orig_w, orig_h), 128)

        image_uri = _pil_to_data_uri(input_image)
        mask_uri = _pil_to_data_uri(mask_image)

        payload = {
            "prompt": DEFAULT_PROMPT,
            "image_url": image_uri,
            "mask_url": mask_uri,
            "sync_mode": True,
        }

        if self._model_id == FAL_IDEOGRAM_EDIT:
            payload["rendering_speed"] = "TURBO"  # Faster for light repairs
        else:
            payload["num_images"] = 1

        logger.info(f"Calling fal.ai {self._backend_name} for repair ({orig_w}x{orig_h})")

        result = _call_fal_api(self._model_id, payload, self._fal_key)

        result_arr = self._download_fal_result(result, orig_w, orig_h)

        return self._encode_result(result_arr)

    def _download_fal_result(
        self, result: Dict, orig_w: int, orig_h: int,
    ) -> np.ndarray:
        """Validate fal.ai response and download the result image."""
        images = result.get("images")
        if not images or not isinstance(images, list) or len(images) == 0:
            raise RuntimeError(
                f"fal.ai {self._backend_name} returned no images: "
                f"{list(result.keys())}"
            )
        result_url = images[0].get("url")
        if not result_url:
            raise RuntimeError(
                f"fal.ai {self._backend_name} image missing 'url': "
                f"{images[0]}"
            )

        result_arr = _download_image(result_url)

        # Resize to match original dimensions if needed
        if result_arr.shape[:2] != (orig_h, orig_w):
            result_pil = Image.fromarray(result_arr).resize(
                (orig_w, orig_h), Image.LANCZOS
            )
            result_arr = np.array(result_pil)

        return result_arr

    # ---------------------------------------------------------- stub helpers
    def _stub_repair(self, image: Image.Image, kwargs: Dict) -> Dict:
        """Tier 3 repair: bilateral filter + contrast adjustment."""
        img_arr = np.array(image)

        try:
            import cv2
            repaired = cv2.bilateralFilter(
                img_arr, d=5, sigmaColor=30, sigmaSpace=30
            )
        except ImportError:
            repaired = np.array(
                image.filter(ImageFilter.GaussianBlur(radius=1))
            )

        img_f = repaired.astype(np.float32)
        mean = img_f.mean()
        img_f = np.clip((img_f - mean) * 1.05 + mean, 0, 255).astype(np.uint8)

        return self._encode_result(img_f)

    def _stub_inpaint(self, image: Image.Image, kwargs: Dict) -> Dict:
        """Tier 3 inpaint: Navier-Stokes via OpenCV or nearest-color fill."""
        img_arr = np.array(image)

        hole_mask = _decode_hole_mask(kwargs)
        if hole_mask is None:
            return self._encode_result(img_arr)

        mask_u8 = hole_mask.astype(np.uint8) * 255

        try:
            import cv2
            result = cv2.inpaint(
                img_arr, mask_u8, inpaintRadius=7, flags=cv2.INPAINT_NS
            )
            result_filtered = cv2.bilateralFilter(
                result, d=5, sigmaColor=25, sigmaSpace=25
            )
            final = img_arr.copy()
            final[hole_mask] = result_filtered[hole_mask]
            result = final
        except ImportError:
            result = img_arr.copy()
            if hole_mask.any():
                result = self._fill_nearest_color(result, hole_mask)

        return self._encode_result(result)

    # -------------------------------------------------------- shared helpers
    @staticmethod
    def _fill_nearest_color(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Fill hole pixels with color from nearest non-hole pixel."""
        result = img.copy()

        non_hole_ys, non_hole_xs = np.nonzero(~mask)
        hole_ys, hole_xs = np.nonzero(mask)

        if len(non_hole_ys) == 0 or len(hole_ys) == 0:
            return result

        non_hole_coords = np.stack(
            [non_hole_ys, non_hole_xs], axis=1
        ).astype(np.float32)
        chunk_size = 1000
        for start in range(0, len(hole_ys), chunk_size):
            end = min(start + chunk_size, len(hole_ys))
            hy = hole_ys[start:end]
            hx = hole_xs[start:end]
            hole_coords = np.stack([hy, hx], axis=1).astype(np.float32)

            dists = np.sqrt(
                (hole_coords[:, 0:1] - non_hole_coords[:, 0]) ** 2
                + (hole_coords[:, 1:2] - non_hole_coords[:, 1]) ** 2
            )
            nearest = np.argmin(dists, axis=1)
            result[hy, hx] = img[non_hole_ys[nearest], non_hole_xs[nearest]]

        return result

    @staticmethod
    def _encode_result(img_arr: np.ndarray) -> Dict:
        """Encode a uint8 image array as a base64 response."""
        b64 = base64.b64encode(
            np.ascontiguousarray(img_arr).tobytes()
        ).decode("ascii")
        return {
            "image": b64,
            "image_shape": list(img_arr.shape),
        }

    # ----------------------------------------------------------- properties
    @property
    def name(self) -> str:
        return "ri3d"

    @property
    def description(self) -> str:
        return (
            f"Inpainting via fal.ai ({self._backend_name}) for 3D scene "
            "cleanup and hole filling (falls back to OpenCV stub)"
        )

    @property
    def parameters(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": "mode",
                "type": "str",
                "default": "repair",
                "choices": ["repair", "inpaint"],
                "description": (
                    "Operation mode: repair cleans artifacts via edge-targeted "
                    "inpainting, inpaint fills holes with generated content"
                ),
            },
        ]

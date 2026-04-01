import torch
import numpy as np
from PIL import Image
from typing import Any
import base64
from io import BytesIO
import os
import time

from typing import Any, Dict, List
from models.base import BaseModel
from models import register_model


@register_model("depth-anything-3")
class DepthAnything3Model(BaseModel):
    """
    Depth Anything 3 - Monocular depth estimation

    Parameters you can pass to predict():
        max_size (int): Resize image so longest side is this size. Default: None (no resize)
        colormap (str): "gray" (default), "plasma", "viridis", "magma", "inferno"
        invert (bool): Invert depth map (far=white, near=black). Default: False
        raw (bool): Return raw depth values instead of normalized. Default: False
        metric (bool): Return metric depth in meters with confidence map. Default: False

    Example:
        {"image_url": "...", "params": {"max_size": 512, "colormap": "plasma"}}
        {"image_url": "...", "params": {"metric": True, "max_size": 512}}
    """

    # Available colormaps
    COLORMAPS = {
        "gray": None,
        "plasma": "PLASMA",
        "viridis": "VIRIDIS",
        "magma": "MAGMA",
        "inferno": "INFERNO",
    }

    # =========================================================================
    # Model Documentation (for agents)
    # =========================================================================

    @property
    def description(self) -> str:
        return "Monocular depth estimation (DA3) - predicts depth of every pixel from a single 2D image. Supports both relative depth and metric depth (in meters) with per-pixel confidence maps."

    @property
    def detailed_description(self) -> str:
        return """Depth Anything 3 (DA3) is a state-of-the-art monocular depth estimation model from ByteDance, specifically optimized for single-image depth prediction.

**What it does:**
Given a single 2D image, it predicts the depth (distance from camera) of every pixel, producing a depth map where pixel intensity represents distance.

**Model variant:**
The model variant is controlled by the DA3_MODEL_ID environment variable. Set it to `depth-anything/DA3MONO-LARGE` for relative depth or `depth-anything/DA3METRIC-LARGE` for metric depth output.

**Metric depth mode:**
When `metric=True`, the model returns raw metric depth values in meters along with a per-pixel confidence map (0.0-1.0). Depth and confidence are returned as base64-encoded float32 arrays for efficient transfer. This mode is designed for downstream applications (e.g., ESW) that need absolute distance measurements rather than visual depth maps.

**How it works:**
Uses a vision transformer (ViT) architecture trained on millions of images with pseudo-depth labels. The model learns to recognize visual cues like:
- Object size (smaller = farther)
- Texture gradients (less detail = farther)
- Occlusion (objects in front block objects behind)
- Perspective lines (converging lines indicate depth)

**Input:**
Any RGB image (JPG, PNG, WebP). Works best with natural scenes, indoor/outdoor photos, and images with clear depth variation.

**Output:**
A depth map (same dimensions as input) where:
- By default: bright pixels = close, dark pixels = far (relative depth, normalized 0-255 PNG)
- With invert=True: dark pixels = close, bright pixels = far
- With metric=True: raw float32 depth in meters + float32 confidence map (no normalization, no colormap)"""

    @property
    def use_cases(self) -> List[Dict[str, str]]:
        return [
            {
                "title": "Background Blur / Portrait Mode",
                "description": "Separate foreground subjects from backgrounds to create bokeh/blur effects. The depth map identifies what's close (keep sharp) vs far (blur).",
                "example_prompt": "I want to blur the background of this portrait photo"
            },
            {
                "title": "3D Photo Effects",
                "description": "Create parallax effects or 3D photos by using the depth map to shift layers at different rates.",
                "example_prompt": "Make this photo into a 3D parallax effect"
            },
            {
                "title": "Scene Understanding",
                "description": "Understand the spatial layout of a scene - what's in front, what's behind, where surfaces are.",
                "example_prompt": "Analyze the layout of this room"
            },
            {
                "title": "Object Distance Estimation",
                "description": "Get relative distances between objects in a scene. Note: values are relative, not absolute meters.",
                "example_prompt": "Which objects are closest to the camera?"
            },
            {
                "title": "Image Editing Masks",
                "description": "Use depth as a selection mask for editing - apply effects only to foreground or background.",
                "example_prompt": "I need a mask to select just the foreground"
            },
            {
                "title": "Robotics / AR Applications",
                "description": "Provide depth information for augmented reality placement or robotic navigation (with calibration).",
                "example_prompt": "Get depth data for AR object placement"
            },
        ]

    @property
    def parameter_guide(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": "colormap",
                "technical": "Applies a matplotlib/OpenCV colormap to the grayscale depth values, mapping the 0-255 range to a color gradient.",
                "practical": """
**gray** (default): Classic depth map look. Easy to interpret - bright=close, dark=far. Best for technical use, masks, and when you need to process the output further.

**plasma**: Purple-pink-yellow gradient. Very visually striking. Great for presentations, demos, or when you want the depth to look artistic. Hot colors (yellow) = close, cool colors (purple) = far.

**viridis**: Blue-green-yellow gradient. Perceptually uniform (equal steps look equally different). Good for scientific visualization and accessibility (works for colorblind users).

**magma**: Black-red-yellow gradient. Dramatic, fire-like appearance. Similar to plasma but darker. Good for artistic effects.

**inferno**: Black-red-orange-yellow gradient. Similar to magma with more orange tones. Also good for artistic effects.""",
                "recommendations": [
                    "Use 'gray' for downstream processing (blur effects, masking, 3D conversion)",
                    "Use 'plasma' or 'viridis' for visualization and sharing",
                    "Use 'viridis' for accessibility (colorblind-friendly)",
                ]
            },
            {
                "name": "invert",
                "technical": "Flips the depth values: output = 1.0 - normalized_depth. Changes the mapping from close=bright to close=dark.",
                "practical": """
**False** (default): Near objects are WHITE/bright, far objects are BLACK/dark. This is the standard convention for depth maps.

**True**: Near objects are BLACK/dark, far objects are WHITE/bright. This is sometimes called a 'disparity map' convention.

When to use invert=True:
- When your downstream tool expects the opposite convention
- When creating fog/haze effects (fog increases with distance, so bright=far makes sense)
- For certain 3D software that expects inverted depth""",
                "recommendations": [
                    "Keep False unless your tool specifically needs inverted depth",
                    "For blur effects, False usually works (blur distant things = dark areas)",
                ]
            },
            {
                "name": "max_size",
                "technical": "Resizes the input image so the longest edge equals max_size pixels, maintaining aspect ratio. Processed at this resolution, output matches this size.",
                "practical": """
**None** (default): Process at original resolution. Best quality but slower and uses more memory.

**512**: Good balance of speed and quality. Suitable for most use cases.

**256**: Fast processing, lower detail. Good for previews or when fine detail doesn't matter.

**1024+**: High detail but slow. Only needed for large prints or when fine edges matter.

The depth map resolution matches the processed size, not the original. If you need original resolution, you'll need to upscale the result.""",
                "recommendations": [
                    "Use 512 for most cases - good balance",
                    "Use None (original size) only when you need maximum detail",
                    "For real-time or batch processing, use 256-512",
                ]
            },
            {
                "name": "raw",
                "technical": "When True, includes the raw depth tensor values (before normalization) in the response as a nested array.",
                "practical": """
**False** (default): Returns only the visual depth map (normalized 0-255, encoded as PNG).

**True**: Also returns 'raw_depth' - the actual floating-point depth values from the model. These are relative depth values (not meters).

The raw values are useful for:
- Precise depth comparisons between pixels
- Custom normalization or thresholding
- Scientific analysis
- When you need more than 8-bit precision

Warning: raw=True significantly increases response size (can be 10-100x larger).""",
                "recommendations": [
                    "Keep False unless you need precise depth values",
                    "Use True when building custom visualizations or analysis",
                    "Be aware of large response sizes with raw=True",
                ]
            },
        ]

    @property
    def output_guide(self) -> Dict[str, Any]:
        return {
            "format": "JSON object with depth map image and metadata",
            "fields": {
                "depth_map": "Base64-encoded PNG image of the depth map. Decode with base64.b64decode() to get PNG bytes.",
                "depth_map_url": "If return_url=True, a public URL to the depth map image instead of base64 data.",
                "width": "Width of the output depth map in pixels.",
                "height": "Height of the output depth map in pixels.",
                "depth_min": "Minimum raw depth value found in the image (before normalization). Lower = closer.",
                "depth_max": "Maximum raw depth value found in the image (before normalization). Higher = farther.",
                "params_used": "Dictionary of parameters that were applied to this inference.",
                "raw_depth": "(Only if raw=True) 2D array of raw depth values, shape [height, width].",
            },
            "interpretation": """
**Depth values:**
- depth_min and depth_max show the range of raw depth values
- Larger difference (depth_max - depth_min) = more depth variation in scene
- Similar values = flat scene (wall, sky, etc.)

**Visual depth map:**
- Pixel intensity 0-255 maps to depth_min to depth_max
- In grayscale: 255 (white) = depth_min (closest), 0 (black) = depth_max (farthest)
- With invert=True: 0 (black) = closest, 255 (white) = farthest

**Not absolute distance:**
- Values are RELATIVE depth, not meters or feet
- You can compare pixels within an image but not across images
- For absolute distance, you'd need camera calibration""",
            "tips": [
                "Use depth_min/depth_max to understand if the scene has significant depth variation",
                "For masking, threshold the grayscale depth map (e.g., pixels > 128 = foreground)",
                "The depth map edges may not perfectly align with object edges - this is normal",
            ]
        }

    @property
    def limitations(self) -> List[str]:
        return [
            "Relative depth only when metric=False - does not provide absolute distances in meters/feet",
            "Struggles with reflective surfaces (mirrors, glass, water) - may show incorrect depth",
            "Transparent objects may be ignored or show the depth of objects behind them",
            "Very thin objects (wires, poles) may not be accurately captured",
            "Repeated patterns (tiles, fences) can confuse the model",
            "Sky and very distant objects all appear at similar 'far' depth",
            "Performance degrades on unusual viewpoints (extreme angles, macro shots)",
            "Trained primarily on natural images - may be less accurate on synthetic/CGI images",
            "Confidence maps (metric=True) are model-estimated certainty, not full Bayesian uncertainty estimates",
            "Metric depth accuracy depends on the model variant loaded via DA3_MODEL_ID",
        ]

    @property
    def parameters(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": "colormap",
                "type": "str",
                "default": "gray",
                "choices": list(self.COLORMAPS.keys()),
                "description": "Color scheme for depth visualization. Use 'gray' for processing, 'plasma'/'viridis' for display.",
            },
            {
                "name": "invert",
                "type": "bool",
                "default": False,
                "description": "Invert depth values. False: close=bright. True: close=dark.",
            },
            {
                "name": "max_size",
                "type": "int",
                "default": None,
                "description": "Resize longest edge to this size. None=original. Use 512 for good speed/quality balance.",
            },
            {
                "name": "raw",
                "type": "bool",
                "default": False,
                "description": "Include raw depth values in response. Warning: increases response size significantly.",
            },
            {
                "name": "metric",
                "type": "bool",
                "default": False,
                "description": "Return metric depth in meters with a confidence map. Ignores colormap/invert. Requires DA3METRIC-LARGE.",
            },
        ]

    def __init__(self):
        self.model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    @property
    def name(self) -> str:
        return "Depth-Anything-3"

    def load(self) -> None:
        """Load the Depth Anything 3 model"""
        import os

        hf_token = os.getenv("HF_TOKEN")
        if hf_token:
            print("Logging in to HuggingFace...")
            from huggingface_hub import login
            login(token=hf_token)
        else:
            print("Warning: No HF_TOKEN set - may hit rate limits")

        model_id = os.getenv("DA3_MODEL_ID", "depth-anything/DA3MONO-LARGE")
        print(f"Loading {model_id} on {self.device}...")

        max_retries = 3
        for attempt in range(max_retries):
            try:
                from depth_anything_3.api import DepthAnything3
                self.model = DepthAnything3.from_pretrained(model_id)
                self.model = self.model.to(device=self.device)
                print(f"Model loaded successfully on {self.device}")
                return
            except Exception as e:
                if attempt < max_retries - 1:
                    wait_time = (attempt + 1) * 10
                    print(f"Load failed (attempt {attempt + 1}/{max_retries}): {e}")
                    print(f"Retrying in {wait_time}s...")
                    time.sleep(wait_time)
                else:
                    raise

    def predict(
        self,
        image: Image.Image,
        max_size: int = None,
        colormap: str = "gray",
        invert: bool = False,
        raw: bool = False,
        metric: bool = False,
        **kwargs
    ) -> Any:
        """
        Run depth estimation on an image.

        Args:
            image: Input PIL Image
            max_size: Resize image so longest side is this size (default: no resize)
            colormap: Color scheme - "gray", "plasma", "viridis", "magma", "inferno"
            invert: If True, invert depth (far=white, near=black)
            raw: If True, return raw depth values in response
            metric: If True, return metric depth in meters with confidence map

        Returns:
            dict with depth_map (base64 PNG or float32), width, height, and optional raw values
        """
        if self.model is None:
            raise RuntimeError("Model not loaded")

        # Resize if requested
        original_size = image.size
        if max_size:
            image.thumbnail((max_size, max_size), Image.LANCZOS)
            print(f"Resized from {original_size} to {image.size}")

        # Convert PIL image to numpy array (RGB)
        img_array = np.array(image.convert("RGB"))
        print(f"Input image shape: {img_array.shape}")

        # Run inference
        with torch.no_grad():
            try:
                prediction = self.model.inference([img_array])
            except Exception as e:
                print(f"Inference error: {e}")
                raise

        # Extract depth map
        if hasattr(prediction, 'depth'):
            depth = prediction.depth[0]
        elif isinstance(prediction, dict) and 'depth' in prediction:
            depth = prediction['depth'][0]
        elif isinstance(prediction, (list, tuple)):
            depth = prediction[0]
        else:
            depth = prediction

        # Convert to numpy if tensor
        if torch.is_tensor(depth):
            depth = depth.cpu().numpy()

        # =================================================================
        # Metric depth mode
        # =================================================================
        if metric:
            model_id = os.getenv("DA3_MODEL_ID", "")
            if "METRIC" not in model_id.upper():
                print(f"WARNING: metric=True requested but loaded model is '{model_id}'. "
                      f"Set DA3_MODEL_ID=depth-anything/DA3METRIC-LARGE for true metric depth. "
                      f"Output may be relative depth in arbitrary units, not meters.")
            depth = depth.astype(np.float32)

            # Handle multi-channel output
            if len(depth.shape) == 3:
                depth = depth[0] if depth.shape[0] < depth.shape[-1] else depth[:, :, 0]

            depth_min = float(depth.min())
            depth_max = float(depth.max())

            print(f"Metric depth shape: {depth.shape}, range: [{depth_min:.3f}, {depth_max:.3f}] meters")

            # Extract confidence map (defensive - not all variants expose .conf)
            try:
                if hasattr(prediction, 'conf'):
                    confidence = prediction.conf[0]
                elif isinstance(prediction, dict) and 'conf' in prediction:
                    confidence = prediction['conf'][0]
                else:
                    print("Warning: No confidence map available from model, falling back to ones")
                    confidence = np.ones_like(depth)

                if torch.is_tensor(confidence):
                    confidence = confidence.cpu().numpy()

                confidence = confidence.astype(np.float32)

                if len(confidence.shape) == 3:
                    confidence = confidence[0] if confidence.shape[0] < confidence.shape[-1] else confidence[:, :, 0]

            except Exception as e:
                print(f"Warning: Failed to extract confidence map ({e}), falling back to ones")
                confidence = np.ones_like(depth, dtype=np.float32)

            # Ensure contiguous layout before binary encoding
            depth = np.ascontiguousarray(depth)
            confidence = np.ascontiguousarray(confidence)

            # Base64-encode raw float32 arrays
            depth_b64 = base64.b64encode(depth.tobytes()).decode("utf-8")
            confidence_b64 = base64.b64encode(confidence.tobytes()).decode("utf-8")

            # Use actual depth array dimensions (model may resize internally)
            d_height, d_width = depth.shape[:2]

            result = {
                "depth_map": depth_b64,
                "confidence_map": confidence_b64,
                "width": d_width,
                "height": d_height,
                "depth_min": depth_min,
                "depth_max": depth_max,
                "depth_unit": "meters",
                "params_used": {"metric": True, "max_size": max_size},
            }

            if raw:
                result["raw_depth"] = depth.tolist()
                result["raw_confidence"] = confidence.tolist()

            return result

        # =================================================================
        # Standard (relative) depth mode
        # =================================================================

        # Store raw values
        depth_min, depth_max = float(depth.min()), float(depth.max())

        # Normalize to 0-255
        if depth_max - depth_min > 0:
            depth_normalized = (depth - depth_min) / (depth_max - depth_min)
        else:
            depth_normalized = np.zeros_like(depth)

        # Invert if requested
        if invert:
            depth_normalized = 1.0 - depth_normalized

        # Handle multi-channel output
        if len(depth_normalized.shape) == 3:
            depth_normalized = depth_normalized[0] if depth_normalized.shape[0] < depth_normalized.shape[-1] else depth_normalized[:, :, 0]

        print(f"Depth map shape: {depth_normalized.shape}, range: [{depth_min:.3f}, {depth_max:.3f}]")

        # Apply colormap
        if colormap != "gray" and colormap in self.COLORMAPS:
            import cv2
            cmap = getattr(cv2, f"COLORMAP_{self.COLORMAPS[colormap]}")
            depth_uint8 = (depth_normalized * 255).astype(np.uint8)
            depth_colored = cv2.applyColorMap(depth_uint8, cmap)
            depth_colored = cv2.cvtColor(depth_colored, cv2.COLOR_BGR2RGB)
            depth_image = Image.fromarray(depth_colored)
        else:
            depth_uint8 = (depth_normalized * 255).astype(np.uint8)
            depth_image = Image.fromarray(depth_uint8)

        # Encode as base64 PNG
        buffer = BytesIO()
        depth_image.save(buffer, format="PNG")
        depth_b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")

        result = {
            "depth_map": depth_b64,
            "width": image.width,
            "height": image.height,
            "depth_min": depth_min,
            "depth_max": depth_max,
            "params_used": {
                "max_size": max_size,
                "colormap": colormap,
                "invert": invert,
            }
        }

        # Include raw depth values if requested
        if raw:
            result["raw_depth"] = depth.tolist()

        return result

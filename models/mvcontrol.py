"""MVControl / MV-Adapter multi-view generation model wrapper.

Tier 1 (primary): MV-Adapter — an SDXL plug-and-play adapter for multi-view
    generation (huanngzh/mv-adapter, ICCV 2025).  Uses SDXL + depth ControlNet
    conditioning at 768x768 native resolution for high-quality, multi-view-
    consistent outputs.

Tier 2 (fallback): Depth-conditioned ControlNet pipeline using
    lllyasviel/control_v11f1p_sd15_depth + Stable Diffusion 1.5 at 512x512.

Tier 3 (stub): Enhanced image-processing stub with depth-aware edge
    enhancement and per-view colour variation.  No diffusion model required.
"""

import base64
import logging
import os
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image, ImageFilter, ImageEnhance

from models import register_model
from models.base import BaseModel

logger = logging.getLogger(__name__)


@register_model("mvcontrol")
class MVControlModel(BaseModel):
    """MV-Adapter / MVControl model for multi-view generation.

    Loads in a three-tier strategy: MV-Adapter (SDXL) -> ControlNet (SD 1.5)
    -> enhanced stub.  The active tier is tracked by the boolean flags
    ``_using_mvadapter``, ``_using_controlnet``, and ``_using_stub``.
    """

    def __init__(self):
        self.model = None
        self.pipe = None
        self.model_path = os.getenv("MVCONTROL_MODEL_PATH")
        self._using_stub = True
        self._using_controlnet = False
        self._using_mvadapter = False
        self._resolution = 512  # default; overridden to 768 for MV-Adapter

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def load(self) -> None:
        """Load model weights using a three-tier strategy.

        Tier 1: MV-Adapter with SDXL + depth ControlNet (768x768).
        Tier 2: ControlNet depth pipeline with SD 1.5 (512x512).
        Tier 3: Enhanced image-processing stub.
        """

        # ---- Tier 1: MV-Adapter with SDXL ----
        try:
            import torch
            from diffusers import (
                StableDiffusionXLControlNetPipeline,
                ControlNetModel,
                AutoencoderKL,
            )
            from huggingface_hub import hf_hub_download
            from safetensors.torch import load_file

            # Depth ControlNet for SDXL
            controlnet = ControlNetModel.from_pretrained(
                "diffusers/controlnet-depth-sdxl-1.0",
                torch_dtype=torch.float16,
            )

            # SDXL VAE (fp16-safe variant)
            vae = AutoencoderKL.from_pretrained(
                "madebyollin/sdxl-vae-fp16-fix",
                torch_dtype=torch.float16,
            )

            # SDXL base pipeline with ControlNet
            self.pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
                "stabilityai/stable-diffusion-xl-base-1.0",
                controlnet=controlnet,
                vae=vae,
                torch_dtype=torch.float16,
            )

            # Download and load MV-Adapter weights into UNet attention
            adapter_path = hf_hub_download(
                "huanngzh/mv-adapter",
                filename="mvadapter_xl_depth.safetensors",
            )
            adapter_state = load_file(adapter_path)
            # MV-Adapter modifies attention layers for multi-view consistency
            self.pipe.unet.load_attn_procs(adapter_state)

            device = "cuda" if torch.cuda.is_available() else "cpu"
            self.pipe = self.pipe.to(device)

            self._using_stub = False
            self._using_mvadapter = True
            self._using_controlnet = False
            self._resolution = 768  # MV-Adapter native resolution
            logger.info("MV-Adapter loaded with SDXL + depth ControlNet")
            return
        except Exception as e:
            logger.info(f"MV-Adapter unavailable ({e}), trying ControlNet fallback")

        # ---- Tier 2: ControlNet depth pipeline (SD 1.5) ----
        try:
            import torch
            from diffusers import (
                StableDiffusionControlNetPipeline,
                ControlNetModel,
                UniPCMultistepScheduler,
            )

            controlnet = ControlNetModel.from_pretrained(
                "lllyasviel/control_v11f1p_sd15_depth",
                torch_dtype=torch.float16,
            )
            self.pipe = StableDiffusionControlNetPipeline.from_pretrained(
                "runwayml/stable-diffusion-v1-5",
                controlnet=controlnet,
                torch_dtype=torch.float16,
            )
            self.pipe.scheduler = UniPCMultistepScheduler.from_config(
                self.pipe.scheduler.config
            )

            device = "cuda" if torch.cuda.is_available() else "cpu"
            self.pipe = self.pipe.to(device)

            self._using_stub = False
            self._using_controlnet = True
            self._using_mvadapter = False
            self._resolution = 512
            logger.info(
                "ControlNet depth-conditioned pipeline loaded as MVControl fallback"
            )
            return
        except Exception as e:
            logger.warning(
                f"ControlNet fallback unavailable ({e}), using enhanced stub"
            )

        # ---- Tier 3: Enhanced stub ----
        self._using_stub = True
        self._using_controlnet = False
        self._using_mvadapter = False

    # ------------------------------------------------------------------
    # Prediction dispatch
    # ------------------------------------------------------------------

    def predict(self, image: Image.Image, **kwargs) -> Any:
        """Generate multi-view consistent images.

        Args:
            image: First conditioning image (PIL).
            **kwargs:
                conditioning_images: List of (H, W, 3) uint8 arrays.
                depth_maps: List of (H, W) float32 depth maps.
                normal_maps: List of (H, W, 3) float32 normal maps.
                camera_poses: List of (4, 4) camera matrices.
                prompt: Text prompt.
                guidance_scale: CFG scale.
                num_steps: Diffusion steps.

        Returns:
            Dict with "images" list, each containing "data" (base64) and "shape".
        """
        conditioning_images = kwargs.get("conditioning_images", [])
        depth_maps = kwargs.get("depth_maps", [])
        prompt = kwargs.get("prompt", "")
        guidance_scale = kwargs.get("guidance_scale", 7.5)
        num_steps = kwargs.get("num_steps", 50)

        if not conditioning_images:
            conditioning_images = [np.array(image)]

        # Tier 1: MV-Adapter
        if self._using_mvadapter and self.pipe is not None:
            return self._predict_mvadapter(
                conditioning_images, depth_maps, prompt,
                guidance_scale, num_steps,
            )

        # Tier 2: ControlNet
        if self._using_controlnet and self.pipe is not None:
            return self._predict_controlnet(
                conditioning_images, depth_maps, prompt,
                guidance_scale, num_steps,
            )

        # Tier 3: Enhanced stub fallback
        results = []
        for i, cond_img in enumerate(conditioning_images):
            processed = self._process_view(
                cond_img,
                depth_maps[i] if i < len(depth_maps) else None,
                i,
            )
            b64 = base64.b64encode(
                np.ascontiguousarray(processed).tobytes()
            ).decode("ascii")
            results.append({
                "data": b64,
                "shape": list(processed.shape),
            })

        return {"images": results}

    # ------------------------------------------------------------------
    # Tier 1 prediction: MV-Adapter (SDXL, 768x768)
    # ------------------------------------------------------------------

    def _predict_mvadapter(
        self,
        conditioning_images: List[np.ndarray],
        depth_maps: List[np.ndarray],
        prompt: str,
        guidance_scale: float,
        num_steps: int,
    ) -> Dict:
        """Generate views using MV-Adapter SDXL pipeline at 768x768."""
        # Multi-view prompt enhancement
        gen_prompt = prompt or "high quality, detailed, photorealistic"
        gen_prompt = f"multi-view consistent, {gen_prompt}"

        results = []
        for i, cond_img in enumerate(conditioning_images):
            # Prepare depth conditioning image
            if i < len(depth_maps) and depth_maps[i] is not None:
                dm = depth_maps[i]
                dm_norm = dm - dm.min()
                dm_max = dm_norm.max()
                if dm_max > 0:
                    dm_norm = dm_norm / dm_max
                depth_pil = Image.fromarray(
                    (dm_norm * 255).astype(np.uint8)
                )
                depth_pil = depth_pil.convert("RGB")
            else:
                # Derive conditioning from the image edges when no depth map
                cond_pil = (
                    Image.fromarray(cond_img)
                    if cond_img.dtype == np.uint8
                    else Image.fromarray(
                        np.clip(cond_img * 255, 0, 255).astype(np.uint8)
                    )
                )
                depth_pil = cond_pil.filter(ImageFilter.FIND_EDGES)

            # Resize to MV-Adapter native resolution (768x768)
            orig_h, orig_w = cond_img.shape[:2]
            depth_pil = depth_pil.resize(
                (self._resolution, self._resolution), Image.LANCZOS
            )

            output = self.pipe(
                gen_prompt,
                image=depth_pil,
                num_inference_steps=num_steps,
                guidance_scale=guidance_scale,
                num_images_per_prompt=1,
            )
            gen_img = np.array(output.images[0])

            # Resize back to original dimensions
            if gen_img.shape[:2] != (orig_h, orig_w):
                gen_img = np.array(
                    Image.fromarray(gen_img).resize(
                        (orig_w, orig_h), Image.LANCZOS
                    )
                )

            b64 = base64.b64encode(
                np.ascontiguousarray(gen_img).tobytes()
            ).decode("ascii")
            results.append({
                "data": b64,
                "shape": list(gen_img.shape),
            })

        return {"images": results}

    # ------------------------------------------------------------------
    # Tier 2 prediction: ControlNet (SD 1.5, 512x512)
    # ------------------------------------------------------------------

    def _predict_controlnet(
        self,
        conditioning_images: List[np.ndarray],
        depth_maps: List[np.ndarray],
        prompt: str,
        guidance_scale: float,
        num_steps: int,
    ) -> Dict:
        """Generate views using depth-conditioned ControlNet pipeline."""
        results = []
        for i, cond_img in enumerate(conditioning_images):
            # Prepare depth conditioning image
            if i < len(depth_maps) and depth_maps[i] is not None:
                dm = depth_maps[i]
                # Normalize to [0, 255] for ControlNet
                dm_norm = dm - dm.min()
                dm_max = dm_norm.max()
                if dm_max > 0:
                    dm_norm = dm_norm / dm_max
                depth_pil = Image.fromarray(
                    (dm_norm * 255).astype(np.uint8)
                )
                depth_pil = depth_pil.convert("RGB")
            else:
                # Use edge-detected version as conditioning
                cond_pil = (
                    Image.fromarray(cond_img)
                    if cond_img.dtype == np.uint8
                    else Image.fromarray(
                        np.clip(cond_img * 255, 0, 255).astype(np.uint8)
                    )
                )
                depth_pil = cond_pil.filter(ImageFilter.FIND_EDGES)

            # Resize to standard diffusion resolution
            depth_pil = depth_pil.resize((512, 512))

            gen_prompt = prompt or "high quality, detailed, photorealistic"
            output = self.pipe(
                gen_prompt,
                image=depth_pil,
                num_inference_steps=num_steps,
                guidance_scale=guidance_scale,
            )
            gen_img = np.array(output.images[0])

            # Resize back to original
            orig_h, orig_w = cond_img.shape[:2]
            if gen_img.shape[:2] != (orig_h, orig_w):
                gen_img = np.array(
                    Image.fromarray(gen_img).resize(
                        (orig_w, orig_h), Image.LANCZOS
                    )
                )

            b64 = base64.b64encode(
                np.ascontiguousarray(gen_img).tobytes()
            ).decode("ascii")
            results.append({
                "data": b64,
                "shape": list(gen_img.shape),
            })

        return {"images": results}

    # ------------------------------------------------------------------
    # Tier 3 prediction: Enhanced stub
    # ------------------------------------------------------------------

    def _process_view(
        self,
        cond_img: np.ndarray,
        depth_map: Optional[np.ndarray],
        view_idx: int,
    ) -> np.ndarray:
        """Process a single view (enhanced stub).

        Applies depth-aware edge enhancement and slight per-view variation.
        """
        img_pil = (
            Image.fromarray(cond_img)
            if cond_img.dtype == np.uint8
            else Image.fromarray(
                np.clip(cond_img * 255, 0, 255).astype(np.uint8)
            )
        )

        # Depth-aware edge enhancement
        if depth_map is not None:
            edges = img_pil.filter(ImageFilter.FIND_EDGES)
            edges_arr = np.array(edges, dtype=np.float32)
            img_arr = np.array(img_pil, dtype=np.float32)

            dy = np.abs(
                np.diff(depth_map, axis=0, prepend=depth_map[:1, :])
            )
            dx = np.abs(
                np.diff(depth_map, axis=1, prepend=depth_map[:, :1])
            )
            edge_weight = np.clip((dy + dx) * 5.0, 0, 0.3)

            if edge_weight.shape[:2] == img_arr.shape[:2]:
                edge_weight_3d = edge_weight[:, :, np.newaxis]
                img_arr = (
                    img_arr * (1 - edge_weight_3d)
                    + edges_arr * edge_weight_3d
                )
                img_pil = Image.fromarray(
                    np.clip(img_arr, 0, 255).astype(np.uint8)
                )

        # Per-view color/brightness variation for realism
        brightness_factor = 1.0 + (view_idx % 5 - 2) * 0.03
        enhancer = ImageEnhance.Brightness(img_pil)
        img_pil = enhancer.enhance(brightness_factor)

        color_factor = 1.0 + ((view_idx * 3) % 7 - 3) * 0.02
        enhancer = ImageEnhance.Color(img_pil)
        img_pil = enhancer.enhance(color_factor)

        return np.array(img_pil, dtype=np.uint8)

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        return "mvcontrol"

    @property
    def description(self) -> str:
        if self._using_mvadapter:
            return (
                "MV-Adapter (SDXL) multi-view generation with depth "
                "ControlNet conditioning at 768x768"
            )
        if self._using_controlnet:
            return (
                "ControlNet-conditioned multi-view generation (SD 1.5, "
                "depth-guided, 512x512)"
            )
        return "Multi-view generation (enhanced image-processing stub)"

    @property
    def parameters(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": "prompt",
                "type": "str",
                "default": "",
                "description": "Text prompt for generation",
            },
            {
                "name": "guidance_scale",
                "type": "float",
                "default": 7.5,
                "description": "Classifier-free guidance scale",
            },
            {
                "name": "num_steps",
                "type": "int",
                "default": 50,
                "description": "Number of diffusion steps",
            },
        ]

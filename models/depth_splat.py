"""
DepthSplat wrapper for generating Gaussian Splat PLY files from images + depth maps.

This is a standalone wrapper (not using @register_model / BaseModel) because
DepthSplat has a different interface: multi-image + camera params, not single-image predict.
"""

import logging
from typing import Tuple

import numpy as np

logger = logging.getLogger(__name__)


def generate_camera_poses(
    grid_rows: int,
    grid_cols: int,
    tile_size: int,
    camera_angle_deg: float = 35.0,
    tile_height: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute normalized intrinsics and camera-to-world extrinsics for a single
    overhead view at the given angle (OpenCV convention).

    Args:
        grid_rows: Number of tile rows.
        grid_cols: Number of tile columns.
        tile_size: Tile width in pixels.
        camera_angle_deg: Camera pitch angle in degrees from horizontal.
        tile_height: Tile height in pixels. If 0, defaults to tile_size (square).

    Returns:
        intrinsics: (3, 3) normalized intrinsic matrix
        extrinsics: (4, 4) camera-to-world matrix
    """
    if tile_height <= 0:
        tile_height = tile_size
    # Clamp to minimum 5 degrees to avoid degenerate side-on poses
    camera_angle_deg = max(camera_angle_deg, 5.0)
    total_width = grid_cols * tile_size
    total_height = grid_rows * tile_height

    # Focal length: assume ~60 degree horizontal FOV equivalent
    focal_px = total_width / (2.0 * np.tan(np.radians(30)))
    cx = total_width / 2.0
    cy = total_height / 2.0

    # Normalized intrinsics (divide by image dimensions)
    intrinsics = np.array([
        [focal_px / total_width, 0.0, cx / total_width],
        [0.0, focal_px / total_height, cy / total_height],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)

    # Camera-to-world: camera looking down at an angle
    angle_rad = np.radians(camera_angle_deg)

    # Camera positioned above and behind center, looking down
    # Distance from center based on scene size
    scene_size = max(total_width, total_height)
    distance = scene_size * 1.5

    # Rotation: pitch down by camera_angle from horizontal
    cos_a = np.cos(angle_rad)
    sin_a = np.sin(angle_rad)

    # OpenCV convention: Z forward, Y down, X right
    # Rotate around X axis to look downward
    R = np.array([
        [1.0, 0.0, 0.0],
        [0.0, cos_a, -sin_a],
        [0.0, sin_a, cos_a],
    ], dtype=np.float64)

    # Translation: position camera above the scene center
    t = np.array([0.0, -distance * cos_a, -distance * sin_a], dtype=np.float64)

    extrinsics = np.eye(4, dtype=np.float64)
    extrinsics[:3, :3] = R
    extrinsics[:3, 3] = t

    return intrinsics, extrinsics


def export_ply(
    means: np.ndarray,
    colors: np.ndarray,
    opacities: np.ndarray,
    scales: np.ndarray,
    rotations: np.ndarray,
) -> bytes:
    """
    Serialize Gaussian parameters to standard binary PLY format.

    Each point has 17 floats:
        xyz (3), normals (3), f_dc RGB (3), opacity (1), scale xyz (3), rotation quaternion (4)

    Args:
        means: (N, 3) positions
        colors: (N, 3) RGB colors in [0, 1]
        opacities: (N,) opacity values
        scales: (N, 3) scale values
        rotations: (N, 4) rotation quaternions (wxyz)

    Returns:
        Binary PLY file contents as bytes
    """
    n_points = means.shape[0]

    # Build PLY header
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n_points}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property float nx\n"
        "property float ny\n"
        "property float nz\n"
        "property float f_dc_0\n"
        "property float f_dc_1\n"
        "property float f_dc_2\n"
        "property float opacity\n"
        "property float scale_0\n"
        "property float scale_1\n"
        "property float scale_2\n"
        "property float rot_0\n"
        "property float rot_1\n"
        "property float rot_2\n"
        "property float rot_3\n"
        "end_header\n"
    )

    header_bytes = header.encode("ascii")

    # Ensure arrays are float32
    means = means.astype(np.float32)
    colors = colors.astype(np.float32)
    opacities = opacities.astype(np.float32).reshape(-1)
    scales = scales.astype(np.float32)
    rotations = rotations.astype(np.float32)

    # Normals: zero (not used for Gaussian splats)
    normals = np.zeros((n_points, 3), dtype=np.float32)

    # Build contiguous array of all 17 floats per point and serialize
    packed = np.column_stack([
        means, normals, colors, opacities.reshape(-1, 1), scales, rotations,
    ]).astype('<f4')  # (N, 17), little-endian float32

    return header_bytes + packed.tobytes()


class DepthSplatWrapper:
    """Wrapper around DepthSplat for generating Gaussian splat PLY files."""

    def __init__(self):
        self.model = None
        self.device = None

    def load(self):
        """Load the DepthSplat model."""
        try:
            import torch
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            logger.info(f"DepthSplat will use device: {self.device}")

            from depthsplat.model import DepthSplat
            from huggingface_hub import hf_hub_download
            import json

            # Download config and checkpoint
            config_path = hf_hub_download("haofeixu/depthsplat", "config.json")
            ckpt_path = hf_hub_download("haofeixu/depthsplat", "model.ckpt")

            with open(config_path, "r") as f:
                config = json.load(f)

            self.model = DepthSplat(**config)

            # Load checkpoint
            checkpoint = torch.load(ckpt_path, map_location=self.device)
            if "state_dict" in checkpoint:
                self.model.load_state_dict(checkpoint["state_dict"])
            else:
                self.model.load_state_dict(checkpoint)

            self.model = self.model.to(self.device)
            self.model.eval()
            logger.info("DepthSplat model loaded successfully")

        except ImportError:
            logger.warning(
                "DepthSplat not installed. Falling back to depth-based point cloud generation. "
                "Install with: pip install git+https://github.com/cvg/depthsplat.git"
            )
            self.model = None
        except Exception as e:
            logger.warning(f"Failed to load DepthSplat model: {e}. Using fallback.")
            self.model = None

    def generate_splat(
        self,
        image: np.ndarray,
        depth: np.ndarray,
        intrinsics: np.ndarray,
        extrinsics: np.ndarray,
    ) -> dict:
        """
        Generate Gaussian splat parameters from image + depth.

        If DepthSplat model is available, uses it for inference.
        Otherwise, falls back to depth-based point cloud generation.

        Args:
            image: (H, W, 3) RGB image, uint8
            depth: (H, W) depth map, float32 normalized [0, 1]
            intrinsics: (3, 3) normalized intrinsic matrix
            extrinsics: (4, 4) camera-to-world matrix

        Returns:
            Dict with keys: means, colors, opacities, scales, rotations
        """
        if self.model is not None:
            return self._generate_with_model(image, depth, intrinsics, extrinsics)
        else:
            return self._generate_from_depth(image, depth, intrinsics, extrinsics)

    def _generate_with_model(
        self,
        image: np.ndarray,
        depth: np.ndarray,
        intrinsics: np.ndarray,
        extrinsics: np.ndarray,
    ) -> dict:
        """Generate splat using the DepthSplat neural network."""
        import torch

        h, w = image.shape[:2]

        # Prepare input tensors
        img_tensor = torch.from_numpy(image).float().permute(2, 0, 1).unsqueeze(0) / 255.0
        depth_tensor = torch.from_numpy(depth).float().unsqueeze(0).unsqueeze(0)
        intrinsics_tensor = torch.from_numpy(intrinsics).float().unsqueeze(0)
        extrinsics_tensor = torch.from_numpy(extrinsics).float().unsqueeze(0)

        img_tensor = img_tensor.to(self.device)
        depth_tensor = depth_tensor.to(self.device)
        intrinsics_tensor = intrinsics_tensor.to(self.device)
        extrinsics_tensor = extrinsics_tensor.to(self.device)

        with torch.no_grad():
            output = self.model(
                images=img_tensor,
                depths=depth_tensor,
                intrinsics=intrinsics_tensor,
                extrinsics=extrinsics_tensor,
            )

        # Extract Gaussian parameters from model output
        means = output["means"][0].cpu().numpy()
        colors = output["colors"][0].cpu().numpy()
        opacities = output["opacities"][0].cpu().numpy()
        scales = output["scales"][0].cpu().numpy()
        rotations = output["rotations"][0].cpu().numpy()

        return {
            "means": means,
            "colors": colors,
            "opacities": opacities,
            "scales": scales,
            "rotations": rotations,
        }

    def _generate_from_depth(
        self,
        image: np.ndarray,
        depth: np.ndarray,
        intrinsics: np.ndarray,
        extrinsics: np.ndarray,
    ) -> dict:
        """
        Fallback: generate Gaussian splat from depth map by back-projecting
        pixels into 3D space. Each pixel becomes a Gaussian.
        """
        h, w = image.shape[:2]

        # Subsample for performance (target ~100k points max)
        max_points = 100_000
        total_pixels = h * w
        step = max(1, int(np.sqrt(total_pixels / max_points)))

        ys = np.arange(0, h, step)
        xs = np.arange(0, w, step)
        yy, xx = np.meshgrid(ys, xs, indexing='ij')
        yy = yy.flatten()
        xx = xx.flatten()

        n_points = len(yy)

        # Get depth values at sampled positions
        d = depth[yy, xx].astype(np.float64)

        # Filter out zero/near-zero depth
        valid = d > 0.01
        yy, xx, d = yy[valid], xx[valid], d[valid]
        n_points = len(yy)

        if n_points == 0:
            # Return a single dummy point if no valid depth
            return {
                "means": np.zeros((1, 3), dtype=np.float32),
                "colors": np.zeros((1, 3), dtype=np.float32),
                "opacities": np.ones((1,), dtype=np.float32),
                "scales": np.ones((1, 3), dtype=np.float32) * -5.0,
                "rotations": np.array([[1, 0, 0, 0]], dtype=np.float32),
            }

        # Unnormalize intrinsics
        K = intrinsics.copy()
        K[0, :] *= w
        K[1, :] *= h

        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]

        # Scale depth to reasonable scene units
        depth_scale = max(w, h) * 0.5
        d_scaled = d * depth_scale

        # Back-project to camera coordinates
        x_cam = (xx.astype(np.float64) - cx) * d_scaled / fx
        y_cam = (yy.astype(np.float64) - cy) * d_scaled / fy
        z_cam = d_scaled

        points_cam = np.stack([x_cam, y_cam, z_cam], axis=-1)  # (N, 3)

        # Transform to world coordinates
        R = extrinsics[:3, :3]
        t = extrinsics[:3, 3]
        points_world = (R @ points_cam.T).T + t  # (N, 3)

        # Colors from image (normalized to [0, 1])
        colors = image[yy, xx].astype(np.float32) / 255.0

        # Opacities: all fully opaque (in logit space, ~0.99 opacity)
        opacities = np.full(n_points, 2.0, dtype=np.float32)

        # Scales: based on point spacing (in log space)
        point_spacing = depth_scale * step / fx
        log_scale = np.log(max(point_spacing * 0.5, 1e-6))
        scales = np.full((n_points, 3), log_scale, dtype=np.float32)

        # Rotations: identity quaternion (wxyz)
        rotations = np.zeros((n_points, 4), dtype=np.float32)
        rotations[:, 0] = 1.0  # w = 1

        return {
            "means": points_world.astype(np.float32),
            "colors": colors,
            "opacities": opacities,
            "scales": scales,
            "rotations": rotations,
        }

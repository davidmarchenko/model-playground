#!/usr/bin/env python3
"""
Simple Depth Map to 3D Mesh Converter (No Blender Required)

Uses numpy and trimesh to convert depth maps to 3D meshes.
Lighter weight than the Blender version, good for quick conversions.

Requirements:
    pip install numpy pillow trimesh pyglet

Usage:
    python depth_to_mesh_simple.py \
        --depth depth_map.png \
        --texture original_image.png \
        --output terrain.glb \
        --height-scale 0.3

    # Preview the mesh (opens viewer)
    python depth_to_mesh_simple.py \
        --depth depth_map.png \
        --texture original_image.png \
        --output terrain.glb \
        --preview

Author: Model Playground
"""

import argparse
import numpy as np
from PIL import Image
from pathlib import Path

# Handle Pillow version compatibility
try:
    RESAMPLE_BILINEAR = Image.Resampling.BILINEAR
except AttributeError:
    RESAMPLE_BILINEAR = Image.BILINEAR  # Pillow < 10


def depth_to_heightmap_mesh(
    depth_array: np.ndarray,
    texture_array: np.ndarray = None,
    height_scale: float = 0.3,
    resolution: int = None,
) -> "trimesh.Trimesh":
    """
    Convert a depth map to a 3D mesh using heightmap displacement.

    Args:
        depth_array: 2D numpy array (grayscale, 0-1 or 0-255).
        texture_array: Optional 3D numpy array (RGB) for vertex colors.
        height_scale: How much to exaggerate height differences.
        resolution: Downsample to this resolution (None = use original).

    Returns:
        trimesh.Trimesh object.
    """
    import trimesh

    # Normalize depth to 0-1
    depth = np.array(depth_array, dtype=np.float32)
    if depth.max() > 1:
        depth = depth / 255.0

    # Optionally downsample for performance
    if resolution and (depth.shape[0] > resolution or depth.shape[1] > resolution):
        from PIL import Image as PILImage
        depth_img = PILImage.fromarray((depth * 255).astype(np.uint8))
        aspect = depth.shape[1] / depth.shape[0]
        if aspect > 1:
            new_size = (resolution, int(resolution / aspect))
        else:
            new_size = (int(resolution * aspect), resolution)
        depth_img = depth_img.resize(new_size, RESAMPLE_BILINEAR)
        depth = np.array(depth_img, dtype=np.float32) / 255.0

        if texture_array is not None:
            tex_img = PILImage.fromarray(texture_array.astype(np.uint8))
            tex_img = tex_img.resize(new_size, RESAMPLE_BILINEAR)
            texture_array = np.array(tex_img)

    height, width = depth.shape

    # Create vertex grid
    x = np.linspace(-1, 1, width)
    y = np.linspace(-1, 1, height)
    xx, yy = np.meshgrid(x, y)

    # Z is the depth value scaled by height_scale
    zz = depth * height_scale

    # Flatten to vertices (N x 3)
    vertices = np.stack([xx.flatten(), yy.flatten(), zz.flatten()], axis=1)

    # Create faces (two triangles per grid cell)
    faces = []
    for i in range(height - 1):
        for j in range(width - 1):
            # Vertex indices for this cell
            v00 = i * width + j
            v01 = i * width + (j + 1)
            v10 = (i + 1) * width + j
            v11 = (i + 1) * width + (j + 1)

            # Two triangles
            faces.append([v00, v10, v01])
            faces.append([v01, v10, v11])

    faces = np.array(faces)

    # Create mesh
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces)

    # Add vertex colors from texture if provided
    if texture_array is not None:
        tex = np.array(texture_array, dtype=np.uint8)
        if tex.shape[:2] != depth.shape:
            # Resize texture to match depth
            tex_img = Image.fromarray(tex)
            tex_img = tex_img.resize((width, height), RESAMPLE_BILINEAR)
            tex = np.array(tex_img)

        # Flatten to vertex colors (N x 4 with alpha)
        colors = tex.reshape(-1, 3)
        colors = np.hstack([colors, np.full((colors.shape[0], 1), 255)])
        mesh.visual.vertex_colors = colors

    # Compute normals
    mesh.fix_normals()

    return mesh


def create_terrain_mesh(
    depth_path: str,
    texture_path: str,
    output_path: str,
    height_scale: float = 0.3,
    resolution: int = 512,
    preview: bool = False,
) -> str:
    """
    Create a 3D terrain mesh from depth map and texture files.

    Args:
        depth_path: Path to grayscale depth map.
        texture_path: Path to color texture.
        output_path: Output path (.glb, .obj, .ply, .stl).
        height_scale: Height exaggeration factor.
        resolution: Max resolution (downsamples if larger).
        preview: Open interactive preview window.

    Returns:
        Path to exported file.
    """
    import trimesh

    print(f"Loading images...")
    depth_img = Image.open(depth_path).convert("L")
    texture_img = Image.open(texture_path).convert("RGB")

    depth_array = np.array(depth_img)
    texture_array = np.array(texture_img)

    print(f"  Depth: {depth_array.shape}")
    print(f"  Texture: {texture_array.shape}")

    print(f"Creating mesh (resolution={resolution}, height_scale={height_scale})...")
    mesh = depth_to_heightmap_mesh(
        depth_array=depth_array,
        texture_array=texture_array,
        height_scale=height_scale,
        resolution=resolution,
    )

    print(f"  Vertices: {len(mesh.vertices):,}")
    print(f"  Faces: {len(mesh.faces):,}")

    # Preview if requested
    if preview:
        print("Opening preview...")
        mesh.show()

    # Export
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Exporting to {output_path}...")
    mesh.export(str(output_path))

    print(f"Done! Exported: {output_path}")
    return str(output_path)


def create_terrain_from_base64(
    depth_b64: str,
    texture_b64: str,
    output_path: str,
    height_scale: float = 0.3,
    resolution: int = 512,
) -> str:
    """
    Create terrain mesh from base64-encoded images.
    Useful for integration with Model Playground API responses.

    Args:
        depth_b64: Base64-encoded depth map PNG.
        texture_b64: Base64-encoded texture PNG.
        output_path: Output path for mesh.
        height_scale: Height exaggeration.
        resolution: Max resolution.

    Returns:
        Path to exported file.
    """
    import base64
    from io import BytesIO
    import tempfile

    # Decode images
    depth_bytes = base64.b64decode(depth_b64)
    texture_bytes = base64.b64decode(texture_b64)

    depth_img = Image.open(BytesIO(depth_bytes))
    texture_img = Image.open(BytesIO(texture_bytes))

    # Save to temp files and use main function
    with tempfile.TemporaryDirectory() as tmpdir:
        depth_path = Path(tmpdir) / "depth.png"
        texture_path = Path(tmpdir) / "texture.png"

        depth_img.save(depth_path)
        texture_img.save(texture_path)

        return create_terrain_mesh(
            depth_path=str(depth_path),
            texture_path=str(texture_path),
            output_path=output_path,
            height_scale=height_scale,
            resolution=resolution,
        )


def main():
    parser = argparse.ArgumentParser(
        description="Convert depth map to 3D mesh (simple version, no Blender)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Basic conversion
    python depth_to_mesh_simple.py -d depth.png -t texture.png -o terrain.glb

    # With preview window
    python depth_to_mesh_simple.py -d depth.png -t texture.png -o terrain.glb --preview

    # High resolution with dramatic height
    python depth_to_mesh_simple.py -d depth.png -t texture.png -o terrain.glb \\
        --height-scale 0.5 --resolution 1024
        """
    )

    parser.add_argument(
        "--depth", "-d",
        required=True,
        help="Path to depth map (grayscale PNG)"
    )
    parser.add_argument(
        "--texture", "-t",
        required=True,
        help="Path to texture image (RGB)"
    )
    parser.add_argument(
        "--output", "-o",
        required=True,
        help="Output path (.glb, .obj, .ply, .stl)"
    )
    parser.add_argument(
        "--height-scale",
        type=float,
        default=0.3,
        help="Height exaggeration factor (default: 0.3)"
    )
    parser.add_argument(
        "--resolution",
        type=int,
        default=512,
        help="Max mesh resolution (default: 512)"
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Open interactive 3D preview"
    )

    args = parser.parse_args()

    create_terrain_mesh(
        depth_path=args.depth,
        texture_path=args.texture,
        output_path=args.output,
        height_scale=args.height_scale,
        resolution=args.resolution,
        preview=args.preview,
    )


if __name__ == "__main__":
    main()

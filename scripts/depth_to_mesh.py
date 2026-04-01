#!/usr/bin/env python3
"""
Depth Map to 3D Mesh Converter using Blender

Converts a depth map (grayscale heightmap) into a 3D terrain mesh with
the original image as a texture. Exports as .glb for use in web viewers
(Three.js, Babylon.js, etc.) or other 3D applications.

Requirements:
    - Blender 3.0+ (run this script with Blender's Python)
    - Or: pip install bpy (standalone Blender as Python module)

Usage:
    # Run with Blender
    blender --background --python depth_to_mesh.py -- \
        --depth depth_map.png \
        --texture original_image.png \
        --output terrain.glb \
        --height-scale 0.3

    # Or as Python module (if bpy is installed)
    python depth_to_mesh.py \
        --depth depth_map.png \
        --texture original_image.png \
        --output terrain.glb

    # From Python code
    from depth_to_mesh import create_terrain_mesh
    create_terrain_mesh("depth.png", "texture.png", "output.glb", height_scale=0.3)

Author: Model Playground
"""

import argparse
import os
import sys
from pathlib import Path

# Handle Blender's argument passing (-- separates blender args from script args)
if "--" in sys.argv:
    argv = sys.argv[sys.argv.index("--") + 1:]
else:
    argv = sys.argv[1:]

try:
    import bpy
    import bmesh
    HAS_BPY = True
except ImportError:
    HAS_BPY = False
    print("Warning: bpy not available. Install Blender or run with 'blender --python'")


def create_terrain_mesh(
    depth_path: str,
    texture_path: str,
    output_path: str,
    height_scale: float = 0.3,
    subdivisions: int = 256,
    mesh_size: float = 10.0,
    smooth_shading: bool = True,
    apply_modifiers: bool = True,
) -> str:
    """
    Create a 3D terrain mesh from a depth map and texture.

    Args:
        depth_path: Path to grayscale depth map (PNG). White = high, black = low.
        texture_path: Path to color texture image (PNG/JPG).
        output_path: Output path for 3D model (.glb, .gltf, .obj, .fbx).
        height_scale: How much to exaggerate height (0.1 = subtle, 1.0 = dramatic).
        subdivisions: Mesh resolution (higher = more detail, slower).
        mesh_size: Size of the mesh in Blender units.
        smooth_shading: Apply smooth shading to the mesh.
        apply_modifiers: Bake displacement into mesh (vs. keeping as modifier).

    Returns:
        Path to the exported file.
    """
    if not HAS_BPY:
        raise RuntimeError("Blender Python (bpy) not available. Run with Blender.")

    # Validate inputs
    depth_path = Path(depth_path)
    texture_path = Path(texture_path)
    output_path = Path(output_path)

    if not depth_path.exists():
        raise FileNotFoundError(f"Depth map not found: {depth_path}")
    if not texture_path.exists():
        raise FileNotFoundError(f"Texture not found: {texture_path}")

    print(f"Creating terrain mesh...")
    print(f"  Depth map: {depth_path}")
    print(f"  Texture: {texture_path}")
    print(f"  Output: {output_path}")
    print(f"  Height scale: {height_scale}")
    print(f"  Subdivisions: {subdivisions}")

    # Clear existing scene
    bpy.ops.wm.read_factory_settings(use_empty=True)

    # Create a plane
    bpy.ops.mesh.primitive_plane_add(size=mesh_size, location=(0, 0, 0))
    terrain = bpy.context.active_object
    terrain.name = "Terrain"

    # Subdivide the plane for detail
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.subdivide(number_cuts=subdivisions)
    bpy.ops.object.mode_set(mode='OBJECT')

    # Load depth map as image
    depth_image = bpy.data.images.load(str(depth_path.absolute()))

    # Create displacement texture
    depth_tex = bpy.data.textures.new("DepthTexture", type='IMAGE')
    depth_tex.image = depth_image

    # Add displacement modifier
    displace_mod = terrain.modifiers.new("Displacement", type='DISPLACE')
    displace_mod.texture = depth_tex
    displace_mod.texture_coords = 'UV'
    displace_mod.strength = height_scale * mesh_size * 0.5  # Scale relative to mesh size
    displace_mod.mid_level = 0.0  # Black = no displacement

    # Create UV map if it doesn't exist
    if not terrain.data.uv_layers:
        terrain.data.uv_layers.new(name="UVMap")

    # Apply UV projection from top
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.uv.project_from_view(camera_bounds=False, correct_aspect=True, scale_to_bounds=True)
    bpy.ops.object.mode_set(mode='OBJECT')

    # Apply the displacement modifier to bake it into the mesh
    if apply_modifiers:
        bpy.ops.object.modifier_apply(modifier="Displacement")

    # Load texture image
    texture_image = bpy.data.images.load(str(texture_path.absolute()))

    # Create material with texture
    mat = bpy.data.materials.new(name="TerrainMaterial")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links

    # Clear default nodes
    nodes.clear()

    # Create shader nodes
    output_node = nodes.new('ShaderNodeOutputMaterial')
    output_node.location = (400, 0)

    bsdf_node = nodes.new('ShaderNodeBsdfPrincipled')
    bsdf_node.location = (0, 0)

    tex_node = nodes.new('ShaderNodeTexImage')
    tex_node.location = (-400, 0)
    tex_node.image = texture_image

    uv_node = nodes.new('ShaderNodeUVMap')
    uv_node.location = (-600, 0)
    uv_node.uv_map = "UVMap"

    # Connect nodes
    links.new(uv_node.outputs['UV'], tex_node.inputs['Vector'])
    links.new(tex_node.outputs['Color'], bsdf_node.inputs['Base Color'])
    links.new(bsdf_node.outputs['BSDF'], output_node.inputs['Surface'])

    # Assign material to mesh
    terrain.data.materials.append(mat)

    # Apply smooth shading
    if smooth_shading:
        bpy.ops.object.shade_smooth()

    # Recalculate normals
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.normals_make_consistent(inside=False)
    bpy.ops.object.mode_set(mode='OBJECT')

    # Export based on file extension
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ext = output_path.suffix.lower()

    if ext in ['.glb', '.gltf']:
        bpy.ops.export_scene.gltf(
            filepath=str(output_path.absolute()),
            export_format='GLB' if ext == '.glb' else 'GLTF_SEPARATE',
            export_textures=True,
            export_materials='EXPORT',
            export_colors=True,
            use_selection=True,
        )
    elif ext == '.obj':
        bpy.ops.wm.obj_export(
            filepath=str(output_path.absolute()),
            export_selected_objects=True,
            export_materials=True,
            export_uv=True,
        )
    elif ext == '.fbx':
        bpy.ops.export_scene.fbx(
            filepath=str(output_path.absolute()),
            use_selection=True,
            embed_textures=True,
        )
    else:
        raise ValueError(f"Unsupported export format: {ext}. Use .glb, .gltf, .obj, or .fbx")

    print(f"Exported: {output_path}")

    # Get mesh stats
    vertex_count = len(terrain.data.vertices)
    face_count = len(terrain.data.polygons)
    print(f"Mesh stats: {vertex_count:,} vertices, {face_count:,} faces")

    return str(output_path)


def create_terrain_from_arrays(
    depth_array,
    texture_array,
    output_path: str,
    height_scale: float = 0.3,
    mesh_size: float = 10.0,
) -> str:
    """
    Create terrain from numpy arrays (for programmatic use).

    Args:
        depth_array: 2D numpy array (grayscale, 0-255 or 0-1).
        texture_array: 3D numpy array (RGB, shape HxWx3).
        output_path: Output path for 3D model.
        height_scale: Height exaggeration factor.
        mesh_size: Size of the mesh.

    Returns:
        Path to exported file.
    """
    import numpy as np
    from PIL import Image
    import tempfile

    # Normalize depth array
    depth_array = np.array(depth_array, dtype=np.float32)
    if depth_array.max() > 1:
        depth_array = depth_array / 255.0
    depth_array = (depth_array * 255).astype(np.uint8)

    # Save temporary images
    with tempfile.TemporaryDirectory() as tmpdir:
        depth_path = os.path.join(tmpdir, "depth.png")
        texture_path = os.path.join(tmpdir, "texture.png")

        Image.fromarray(depth_array).save(depth_path)
        Image.fromarray(texture_array.astype(np.uint8)).save(texture_path)

        # Calculate subdivisions based on image size
        subdivisions = min(depth_array.shape[0], depth_array.shape[1], 512) // 2

        return create_terrain_mesh(
            depth_path=depth_path,
            texture_path=texture_path,
            output_path=output_path,
            height_scale=height_scale,
            subdivisions=subdivisions,
            mesh_size=mesh_size,
        )


def main():
    parser = argparse.ArgumentParser(
        description="Convert depth map to 3D terrain mesh",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Basic conversion
    blender --background --python depth_to_mesh.py -- \\
        --depth depth.png --texture texture.png --output terrain.glb

    # High detail with dramatic height
    blender --background --python depth_to_mesh.py -- \\
        --depth depth.png --texture texture.png --output terrain.glb \\
        --height-scale 0.5 --subdivisions 512

    # Export as OBJ
    blender --background --python depth_to_mesh.py -- \\
        --depth depth.png --texture texture.png --output terrain.obj
        """
    )

    parser.add_argument(
        "--depth", "-d",
        required=True,
        help="Path to depth map (grayscale PNG, white=high)"
    )
    parser.add_argument(
        "--texture", "-t",
        required=True,
        help="Path to texture image (RGB)"
    )
    parser.add_argument(
        "--output", "-o",
        required=True,
        help="Output path (.glb, .gltf, .obj, .fbx)"
    )
    parser.add_argument(
        "--height-scale",
        type=float,
        default=0.3,
        help="Height exaggeration factor (default: 0.3)"
    )
    parser.add_argument(
        "--subdivisions",
        type=int,
        default=256,
        help="Mesh resolution (default: 256, max ~512 for web)"
    )
    parser.add_argument(
        "--mesh-size",
        type=float,
        default=10.0,
        help="Size of mesh in Blender units (default: 10)"
    )
    parser.add_argument(
        "--no-smooth",
        action="store_true",
        help="Disable smooth shading"
    )

    args = parser.parse_args(argv)

    if not HAS_BPY:
        print("Error: This script must be run with Blender")
        print("Usage: blender --background --python depth_to_mesh.py -- [args]")
        sys.exit(1)

    create_terrain_mesh(
        depth_path=args.depth,
        texture_path=args.texture,
        output_path=args.output,
        height_scale=args.height_scale,
        subdivisions=args.subdivisions,
        mesh_size=args.mesh_size,
        smooth_shading=not args.no_smooth,
    )


if __name__ == "__main__":
    main()

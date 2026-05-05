# -*- coding: utf-8 -*-
"""
Created on Thu Sep 25 17:33:30 2025

@author: mndc5
"""

import trimesh
import pyvista as pv


def glb_to_stl(glb_path, stl_path):
    """
    Convert a GLB/GLTF asset to STL using trimesh.

    Notes:
    - GLB files often contain a *scene graph* (nodes + transforms). Using
      `scene.dump()` ensures the node transforms are applied before export.
    - Some assets include extra helper geometry (logos/planes/billboards).
      `min_faces` can be raised to drop tiny auxiliary pieces.
    """
    glb = trimesh.load(glb_path, force="scene")

    meshes = []
    if isinstance(glb, trimesh.Scene):
        # Returns a list of Trimesh objects with transforms baked in.
        meshes = [m for m in glb.dump(concatenate=False) if isinstance(m, trimesh.Trimesh)]
    elif isinstance(glb, trimesh.Trimesh):
        meshes = [glb]

    if not meshes:
        raise ValueError(f"No mesh geometry found in {glb_path!r}")

    # Optional: drop obvious tiny helper parts
    min_faces = 50
    kept = [m for m in meshes if getattr(m, "faces", None) is not None and len(m.faces) >= min_faces]
    if kept:
        meshes = kept

    combined = trimesh.util.concatenate(meshes)
    combined.export(stl_path)
    print(f"Converted {glb_path} to {stl_path} (meshes: {len(meshes)})")


def debug_list_glb_parts(glb_path, top_n=30):
    """
    Print a quick summary of the scene parts so you can spot
    a "perfect square" plane (typically very flat: one bbox axis ~ 0).
    """
    glb = trimesh.load(glb_path, force="scene")
    if not isinstance(glb, trimesh.Scene):
        print(f"{glb_path}: not a Scene (type={type(glb).__name__})")
        return

    meshes = [m for m in glb.dump(concatenate=False) if isinstance(m, trimesh.Trimesh)]
    rows = []
    for i, m in enumerate(meshes):
        ext = m.bounding_box.extents
        flatness = float(min(ext) / (max(ext) + 1e-12))
        rows.append(
            (
                len(m.faces),
                float(m.area) if hasattr(m, "area") else 0.0,
                flatness,
                tuple(float(x) for x in ext),
                i,
            )
        )

    rows.sort(reverse=True, key=lambda r: (r[1], r[0]))  # by area then faces
    print("faces | area | flatness(min/max) | bbox_extents (x,y,z) | part_index")
    for faces, area, flatness, ext, idx in rows[:top_n]:
        print(f"{faces:5d} | {area:10.3f} | {flatness:16.6f} | {ext!s:24s} | {idx}")
    
    
def visualize_stl_basic(
    stl_path,
    show_dimensions=True,
):
    # Load STL file
    mesh = pv.read(stl_path)

    plotter = pv.Plotter()
    plotter.add_mesh(mesh)

    # Dimension cues that won't be mistaken for mesh geometry.
    if show_dimensions:
        plotter.show_bounds(
            grid="front",
            location="outer",
            all_edges=True,
            ticks="outside",
            xlabel="X",
            ylabel="Y",
            zlabel="Z",
        )

    plotter.show()



if __name__ == "__main__":
    model_name = "GRACE-FO"
    glb_path = model_name + ".glb"
    stl_path = model_name + ".stl"

    debug_list_glb_parts(glb_path)
    glb_to_stl(glb_path, stl_path)
    visualize_stl_basic(stl_path)

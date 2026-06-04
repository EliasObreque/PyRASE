# -*- coding: utf-8 -*-
"""
Registry of satellite geometries built with PyVista.

Centralizes satellite mesh construction so that training scripts only call
``get_sat("name")`` instead of building meshes inline. New geometries are added
here without modifying training scripts.

Each builder function is named ``_build_<name>()`` and returns ``(mesh, meta)``.
All meshes are returned triangulated, cleaned, and with cell normals computed.
"""

import numpy as np
import pyvista as pv


def _build_rect_prism():
    mesh = pv.Cube(x_length=3, y_length=1, z_length=2)
    mesh = mesh.triangulate().clean()
    mesh = mesh.subdivide(1, subfilter='linear').clean()
    mesh = mesh.compute_normals(
        cell_normals=True, point_normals=False, inplace=False
    )

    meta = {
        "lx": 3,
        "ly": 1,
        "lz": 2,
        "A_ref": 2,
        "description": "Rectangular prism 3x1x2",
    }
    return mesh, meta


def _build_6u_deploy_old():
    # Body: 2U(X) x 1U(Y) x 3U(Z) in mm
    body = pv.Box(bounds=(-100, 100, -50, 50, 0, 300))
    # Panel +Y: 2U x 3U x 3mm
    panel_pos = pv.Box(bounds=(-100, 100, 50, 350, 297, 300))
    # Panel -Y: 2U x 3U x 3mm
    panel_neg = pv.Box(bounds=(-100, 100, -350, -50, 297, 300))

    # The three solids overlap, so the merged surface is non-manifold and
    # VTK's linear subdivision filter cannot operate on it directly. Refine
    # each component first (equivalent result), then merge and clean.
    parts = [
        part.triangulate().clean().subdivide(1, subfilter='linear')
        for part in (body, panel_pos, panel_neg)
    ]
    mesh = (parts[0] + parts[1] + parts[2]).triangulate().clean()
    mesh = mesh.compute_normals(
        cell_normals=True, point_normals=False, inplace=False
    )
    normals_z = mesh.cell_normals[:, 2]
    print(f"Cells with normal_z > 0.9: {(normals_z > 0.9).sum()}")
    print(f"Cells with normal_z < -0.9: {(normals_z < -0.9).sum()}")
    print(f"Total cells: {mesh.n_cells}")
    meta = {
        "lx": 200,
        "ly": 700,
        "lz": 300,
        "A_ref": 200 * 300,  # front face, mm^2
        "description": "CubeSat 6U with deployed solar panels (mm) (Old)",
    }
    return mesh, meta


def _build_6u_deploy():
    # Body: 2U(X) x 1U(Y) x 3U(Z) in mm
    thick = 4
    body = pv.Cube(center=(0, 0, 150), x_length=200, y_length=100, z_length=300)
    panel_pos = pv.Cube(center=(0, 200, 300 - thick * 0.5), x_length=192, y_length=300, z_length=thick)
    panel_neg = pv.Cube(center=(0, -200, 300 - thick * 0.5), x_length=192, y_length=300, z_length=thick)

    mesh = (body.triangulate() + panel_pos.triangulate() + panel_neg.triangulate())
    mesh = mesh.compute_normals(cell_normals=True, point_normals=False, inplace=False)

    normals_z = mesh.cell_normals[:, 2]
    print(f"Cells with normal_z > 0.9: {(normals_z > 0.9).sum()}")
    print(f"Cells with normal_z < -0.9: {(normals_z < -0.9).sum()}")
    print(f"Total cells: {mesh.n_cells}")
    meta = {
        "lx": 200,
        "ly": 700,
        "lz": 300,
        "A_ref": 200 * 300,  # front face, mm^2
        "description": "CubeSat 6U with deployed solar panels (mm)",
    }
    return mesh, meta


_REGISTRY = {
    "rect_prism": _build_rect_prism,
    "6u_deploy_old": _build_6u_deploy_old,
    "6u_deploy": _build_6u_deploy,
}


def get_sat(name):
    """
    Returns (mesh, metadata) for a named satellite geometry.

    Parameters:
        name : str - geometry name (e.g. "rect_prism", "6u_deploy")

    Returns:
        mesh : pv.PolyData - triangulated mesh with cell normals computed
        meta : dict - contains 'lx', 'ly', 'lz', 'A_ref', 'description'

    Raises:
        ValueError if name not found, listing available geometries.
    """
    builder = _REGISTRY.get(name)
    if builder is None:
        available = ", ".join(sorted(_REGISTRY))
        raise ValueError(
            f"Unknown satellite geometry '{name}'. "
            f"Available geometries: {available}"
        )
    return builder()

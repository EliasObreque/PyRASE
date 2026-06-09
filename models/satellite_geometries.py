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


def _compute_composite_inertia_6u(mass):
    """Inertia tensor for 6U CubeSat with deployed panels, uniform density.
    All geometry in meters. Returns I about CoM, CoM position, both in meters."""
    # Dimensions in meters
    bx, by, bz = 0.200, 0.100, 0.300  # body
    px, py, pz = 0.192, 0.300, 0.004  # panel
    # Centers in meters
    body_c = np.array([0.0, 0.0, 0.150])
    panel_p_c = np.array([0.0, 0.200, 0.298])
    panel_n_c = np.array([0.0, -0.200, 0.298])
    # Volumes
    v_body = bx * by * bz
    v_panel = px * py * pz
    v_total = v_body + 2 * v_panel
    rho = mass / v_total
    m_body = rho * v_body
    m_panel = rho * v_panel
    # Center of mass
    com = (m_body * body_c + m_panel * panel_p_c + m_panel * panel_n_c) / mass
    # Inertia of a box about its own center
    def box_I(m, lx, ly, lz):
        return (m / 12.0) * np.diag([ly**2 + lz**2, lx**2 + lz**2, lx**2 + ly**2])
    # Parallel axis theorem: shift from part center to assembly CoM
    def shift_I(I_cm, m, part_c, assembly_com):
        d = part_c - assembly_com
        d2 = np.dot(d, d)
        return I_cm + m * (d2 * np.eye(3) - np.outer(d, d))
    I_b = shift_I(box_I(m_body, bx, by, bz), m_body, body_c, com)
    I_pp = shift_I(box_I(m_panel, px, py, pz), m_panel, panel_p_c, com)
    I_pn = shift_I(box_I(m_panel, px, py, pz), m_panel, panel_n_c, com)
    return I_b + I_pp + I_pn, com


def _build_6u_deploy():
    # Body: 2U(X) x 1U(Y) x 3U(Z) in mm
    thick = 4
    pw, pl = 192, 300
    pz_c = 300 - thick * 0.5

    body = pv.Cube(center=(0, 0, 150), x_length=200, y_length=100, z_length=300)
    panel_pos = pv.Cube(center=(0, 200, pz_c), x_length=pw, y_length=pl, z_length=thick)
    panel_neg = pv.Cube(center=(0, -200, pz_c), x_length=pw, y_length=pl, z_length=thick)

    mesh = (body.triangulate() + panel_pos.triangulate() + panel_neg.triangulate())
    mesh = mesh.compute_normals(cell_normals=True, point_normals=False, inplace=False)

    normals_z = mesh.cell_normals[:, 2]
    print(f"Cells with normal_z > 0.9: {(normals_z > 0.9).sum()}")
    print(f"Cells with normal_z < -0.9: {(normals_z < -0.9).sum()}")
    print(f"Total cells: {mesh.n_cells}")

    # N-plate face definitions (18 faces). Units: mm for area and position.
    n = np.float64
    nplate_faces = [
        # Body faces (200 x 100 x 300, center at z=150)
        {"normal": np.array([ 1, 0, 0], dtype=n), "area": 100.0*300.0, "pos": np.array([ 100,    0, 150], dtype=n)},
        {"normal": np.array([-1, 0, 0], dtype=n), "area": 100.0*300.0, "pos": np.array([-100,    0, 150], dtype=n)},
        {"normal": np.array([0,  1, 0], dtype=n), "area": 200.0*300.0, "pos": np.array([   0,   50, 150], dtype=n)},
        {"normal": np.array([0, -1, 0], dtype=n), "area": 200.0*300.0, "pos": np.array([   0,  -50, 150], dtype=n)},
        {"normal": np.array([0, 0,  1], dtype=n), "area": 200.0*100.0, "pos": np.array([   0,    0, 300], dtype=n)},
        {"normal": np.array([0, 0, -1], dtype=n), "area": 200.0*100.0, "pos": np.array([   0,    0,   0], dtype=n)},
        # Panel +Y top/bottom
        {"normal": np.array([0, 0,  1], dtype=n), "area": pw*pl,       "pos": np.array([   0,  200, 300],       dtype=n)},
        {"normal": np.array([0, 0, -1], dtype=n), "area": pw*pl,       "pos": np.array([   0,  200, 300-thick], dtype=n)},
        # Panel +Y edges
        {"normal": np.array([ 1, 0, 0], dtype=n), "area": thick*pl,    "pos": np.array([ pw/2, 200, pz_c], dtype=n)},
        {"normal": np.array([-1, 0, 0], dtype=n), "area": thick*pl,    "pos": np.array([-pw/2, 200, pz_c], dtype=n)},
        {"normal": np.array([0,  1, 0], dtype=n), "area": pw*thick,    "pos": np.array([   0,  350, pz_c], dtype=n)},
        {"normal": np.array([0, -1, 0], dtype=n), "area": pw*thick,    "pos": np.array([   0,   50, pz_c], dtype=n)},
        # Panel -Y top/bottom
        {"normal": np.array([0, 0,  1], dtype=n), "area": pw*pl,       "pos": np.array([   0, -200, 300],       dtype=n)},
        {"normal": np.array([0, 0, -1], dtype=n), "area": pw*pl,       "pos": np.array([   0, -200, 300-thick], dtype=n)},
        # Panel -Y edges
        {"normal": np.array([ 1, 0, 0], dtype=n), "area": thick*pl,    "pos": np.array([ pw/2,-200, pz_c], dtype=n)},
        {"normal": np.array([-1, 0, 0], dtype=n), "area": thick*pl,    "pos": np.array([-pw/2,-200, pz_c], dtype=n)},
        {"normal": np.array([0,  1, 0], dtype=n), "area": pw*thick,    "pos": np.array([   0, -50,  pz_c], dtype=n)},
        {"normal": np.array([0, -1, 0], dtype=n), "area": pw*thick,    "pos": np.array([   0,-350,  pz_c], dtype=n)},
    ]

    mass_6u = 12.0  # kg
    I_body, com_m = _compute_composite_inertia_6u(mass_6u)

    # Faces in SI (m², m) for orbit_propagation — no unit conversion needed downstream
    nplate_faces_m = [
        {"normal": f["normal"].copy(), "area": f["area"] * 1e-6, "pos": f["pos"] * 1e-3}
        for f in nplate_faces
    ]

    meta = {
        "lx": 200,
        "ly": 700,
        "lz": 300,
        "A_ref": 200 * 300,        # front face, mm^2 (mesh units)
        "A_ref_m2": 200 * 300e-6,   # front face, m^2 (SI)
        "mass": mass_6u,
        "nplate_faces": nplate_faces,      # mm units (for validation scripts)
        "nplate_faces_m": nplate_faces_m,  # SI units (for propagation)
        "I_body": I_body,    # kg*m^2, about CoM
        "com_mm": com_m * 1e3,  # CoM in mm (mesh units)
        "com_m": com_m,         # CoM in meters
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
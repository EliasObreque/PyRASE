# -*- coding: utf-8 -*-
"""
Registry of satellite geometries built with PyVista.

Centralizes satellite mesh construction so that training scripts only call
``get_sat("name")`` instead of building meshes inline. New geometries are added
here without modifying training scripts.

Each builder function is named ``_build_<name>()`` and returns ``(mesh, meta)``.
All meshes are returned triangulated, cleaned, and with cell normals computed.
"""

import argparse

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


def _build_aqua_b_nplate_faces():
    """Derive N-plate facets from the simplified box-and-panel STL by merging
    coplanar triangles. Returns a list of {'normal','area','pos'} in SI (m, m^2).
    The simplified STL is in metres and shares the origin and orientation of the
    full STL, so the same 180-deg Y rotation is applied to keep the facets in the
    GT/ANN body frame."""
    m = pv.read('models/Aqua+(B)_n_plate.stl')
    m = m.triangulate()
    m.rotate_y(180, inplace=True)
    m = m.compute_cell_sizes()
    areas = m['Area']
    normals = m.cell_normals
    centers = m.cell_centers().points

    groups = {}
    tol = 4
    for i in range(m.n_cells):
        n = normals[i].astype(np.float64)
        c = centers[i].astype(np.float64)
        a = float(areas[i])
        d = float(np.dot(c, n))
        key = (round(float(n[0]), tol), round(float(n[1]), tol),
               round(float(n[2]), tol), round(d, tol))
        if key not in groups:
            groups[key] = {'normal': n.copy(), 'area': a, 'cen_w': c * a}
        else:
            groups[key]['area'] += a
            groups[key]['cen_w'] += c * a

    faces = []
    for g in groups.values():
        nrm = np.linalg.norm(g['normal'])
        normal = g['normal'] / nrm if nrm > 1e-12 else g['normal']
        faces.append({
            'normal': normal,
            'area': g['area'],
            'pos': g['cen_w'] / g['area'],
        })
    return faces


def _build_aqua_b():
    # STL is in metres. Read, triangulate, and apply the same 180-deg Y rotation
    # used to generate the training data.
    reader = pv.get_reader("./models/Aqua+(B).stl")
    mesh = reader.read()
    mesh = mesh.triangulate()
    mesh.rotate_y(180, inplace=True) # for the training

    # The rest of the pipeline (and the sim scripts' `* 1e-3`) expect the mesh in
    # millimetres like the other geometries, so scale the metre STL up by 1000.
    mesh.points = mesh.points * 1e3
    mesh = mesh.clean()
    mesh = mesh.compute_normals(cell_normals=True, point_normals=False, inplace=False)

    # Bounding-box extents in metres (mesh is in mm here)
    xmin, xmax, ymin, ymax, zmin, zmax = mesh.bounds
    lx = (xmax - xmin) * 1e-3
    ly = (ymax - ymin) * 1e-3
    lz = (zmax - zmin) * 1e-3

    mass_aqua = 2934.0  # kg (Aqua, EO Portal)

    # Reference area for the cannonball baseline: mean of the three
    # bounding-box face areas [m^2]. (Does not affect the ANN or the ground truth.)
    A_ref_m2 = (lx * ly + ly * lz + lx * lz) / 3.0

    # Inertia: uniform-density solid-box approximation about the bounding-box
    # centre. APPROXIMATE — Aqua's true inertia tensor was not available. Only
    # used by the attitude/coupled scenarios; refine before relying on those.
    # I_body = (mass_aqua / 12.0) * np.diag([
    #     ly ** 2 + lz ** 2,
    #     lx ** 2 + lz ** 2,
    #     lx ** 2 + ly ** 2,
    # ])
    I_body = np.array([
        [76750.039, -88.108, 2286.619],
        [-88.108, 82940.322, 4719.126],
        [2286.619, 4719.126, 11324.554],
    ])

    R_y180 = np.array([
        [-1, 0, 0],
        [0, 1, 0],
        [0, 0, -1]
    ])

    I_body = R_y180 @ I_body @ R_y180.T
    com_m = np.zeros(3)  # geometry origin used as reference

    meta = {
        "lx": lx * 1e3,          # mm (mesh units)
        "ly": ly * 1e3,
        "lz": lz * 1e3,
        "A_ref": A_ref_m2 * 1e6,  # mm^2 (mesh units)
        "A_ref_m2": A_ref_m2,     # m^2 (SI)
        "mass": mass_aqua,
        "nplate_faces": None,               # not used; SI facets below
        "nplate_faces_m": _build_aqua_b_nplate_faces(),  # SI (m, m^2), rotated to GT/ANN frame
        "I_body": I_body,         # kg*m^2, box approximation about bounding-box centre
        "com_mm": com_m * 1e3,
        "com_m": com_m,
        "description": "Aqua (B) from STL (metres), rotated 180 deg about Y",
    }
    return mesh, meta


_REGISTRY = {
    "rect_prism": _build_rect_prism,
    "6u_deploy_old": _build_6u_deploy_old,
    "6u_deploy": _build_6u_deploy,
    "aqua_b": _build_aqua_b,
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


def _print_satellite_properties(name, mesh, meta):
    """Print mesh statistics and metadata for a registered geometry."""
    xmin, xmax, ymin, ymax, zmin, zmax = mesh.bounds
    print(f"\n{'=' * 60}")
    print(f"Geometry: {name}")
    print(f"{'=' * 60}")
    print(f"  Description : {meta.get('description', 'n/a')}")
    print(f"  Points      : {mesh.n_points:,}")
    print(f"  Cells       : {mesh.n_cells:,}")
    print(f"  Bounds (mm) : x=[{xmin:.3g}, {xmax:.3g}]  "
          f"y=[{ymin:.3g}, {ymax:.3g}]  z=[{zmin:.3g}, {zmax:.3g}]")
    print(f"  Extents     : lx={meta['lx']:.6g}  ly={meta['ly']:.6g}  lz={meta['lz']:.6g}")
    print(f"  A_ref       : {meta['A_ref']:.6g} mm^2")
    if "A_ref_m2" in meta:
        print(f"  A_ref (SI)  : {meta['A_ref_m2']:.6g} m^2")
    if "mass" in meta:
        print(f"  Mass        : {meta['mass']:.6g} kg")
    if "com_mm" in meta:
        com = meta["com_mm"]
        print(f"  CoM (mm)    : [{com[0]:.6g}, {com[1]:.6g}, {com[2]:.6g}]")
    if "com_m" in meta:
        com = meta["com_m"]
        print(f"  CoM (m)     : [{com[0]:.6g}, {com[1]:.6g}, {com[2]:.6g}]")
    if "I_body" in meta:
        print("  I_body (kg*m^2):")
        print(np.array2string(meta["I_body"], prefix="    "))
    if meta.get("nplate_faces"):
        print(f"  N-plate faces: {len(meta['nplate_faces'])}")
    elif meta.get("nplate_faces_m"):
        faces_m = meta["nplate_faces_m"]
        total_area = sum(f["area"] for f in faces_m)
        print(f"  N-plate faces (SI): {len(faces_m)}  total area {total_area:.3g} m^2")
    if mesh.cell_normals is not None and len(mesh.cell_normals):
        normals_z = mesh.cell_normals[:, 2]
        print(f"  Cells normal_z > 0.9 : {(normals_z > 0.9).sum():,}")
        print(f"  Cells normal_z < -0.9: {(normals_z < -0.9).sum():,}")


def _visualize_satellite(name, mesh, meta, show_nplate=True):
    """Open a PyVista window for one registered geometry."""
    center = np.array(mesh.center, dtype=float)
    axis_len = max(mesh.bounds_size) * 0.35

    pl = pv.Plotter(window_size=[1200, 800])
    pl.add_mesh(
        mesh,
        color="#B0B0B0",
        show_edges=True,
        edge_color="#555555",
        line_width=1,
        opacity=0.85,
    )

    if show_nplate:
        nplate_faces = meta.get("nplate_faces")
        pos_scale = 1.0
        if not nplate_faces and meta.get("nplate_faces_m"):
            nplate_faces = meta["nplate_faces_m"]
            pos_scale = 1e3  # SI (m) -> mesh (mm)
        if nplate_faces:
            arrow_mag = max(mesh.bounds_size) * 0.04
            for face in nplate_faces:
                n = np.asarray(face["normal"], dtype=float)
                pos = np.asarray(face["pos"], dtype=float) * pos_scale
                side = np.sqrt(face["area"]) * pos_scale
                plane = pv.Plane(center=pos, direction=n, i_size=side, j_size=side)
                pl.add_mesh(plane, color="red", opacity=0.25, show_edges=True)
                pl.add_arrows(pos.reshape(1, 3), n.reshape(1, 3), mag=arrow_mag, color="blue")

    if "com_mm" in meta:
        com = np.asarray(meta["com_mm"], dtype=float)
        pl.add_mesh(
            pv.Sphere(radius=max(mesh.bounds_size) * 0.02, center=com),
            color="orange",
        )

    # Body-fixed axis triad at the mesh centre (X=red, Y=green, Z=blue).
    axis_dirs = np.eye(3)
    axis_colors = ["red", "green", "blue"]
    axis_labels = ["+X", "+Y", "+Z"]
    for direction, color, label in zip(axis_dirs, axis_colors, axis_labels):
        pl.add_arrows(
            center.reshape(1, 3),
            direction.reshape(1, 3),
            mag=axis_len,
            color=color,
        )
        tip = center + direction * axis_len * 1.08
        pl.add_point_labels(
            tip.reshape(1, 3),
            [label],
            font_size=18,
            point_size=0,
            shape=None,
            text_color=color,
        )

    pl.show_bounds(
        grid="front",
        location="outer",
        all_edges=True,
        ticks="outside",
        xlabel="X [mm]",
        ylabel="Y [mm]",
        zlabel="Z [mm]",
    )
    pl.show_grid()
    pl.add_axes(
        line_width=4,
        xlabel="X",
        ylabel="Y",
        zlabel="Z",
    )
    pl.add_title(f"{name}: {meta.get('description', '')}", font_size=12)
    pl.camera_position = "iso"
    pl.reset_camera()
    pl.show()


def main():
    parser = argparse.ArgumentParser(
        description="Visualize registered satellite geometries and print properties."
    )
    parser.add_argument(
        "geometries",
        nargs="*",
        help="Geometry keys to load (default: all registered geometries)",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Print properties only; do not open PyVista windows",
    )
    parser.add_argument(
        "--no-nplate",
        action="store_true",
        help="Skip N-plate face overlays in the viewer",
    )
    args = parser.parse_args()

    names = args.geometries or sorted(_REGISTRY)
    for name in names:
        mesh, meta = get_sat(name)
        _print_satellite_properties(name, mesh, meta)
        if not args.no_show:
            _visualize_satellite(name, mesh, meta, show_nplate=not args.no_nplate)


if __name__ == "__main__":
    main()
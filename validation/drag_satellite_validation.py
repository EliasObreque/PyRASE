"""
6U CubeSat drag validation: ray-tracing (PyRASE) vs analytical N-plate.

The N-plate method defines all faces as independent panels with NO
self-occlusion.  The comparison shows where and by how much N-plate
fails when panels shadow the body or each other.

Created by Elias Obreque
"""
import time
import os
import numpy as np
import pyvista as pv
from matplotlib import pyplot as plt
from scipy.spatial.transform import Rotation

from core.monitor import (
    show_local_coefficient_per_angle,
    show_error_local_coefficient_per_angle,
    show_torque_drag_per_angle,
    show_force_drag_per_angle,
)
from core.optimal_ray_tracing import compute_ray_tracing_fast_optimized
from core.compute_perturbation_data import compute_ray_perturbation_step
from core.drag_models import compute_coefficients_schaaf, get_atmospheric_condition


# Rotation matrix to align STL to the expected body frame.
# Adjust if the STL axes differ from: X=2U, Y=1U, Z=3U (long axis).
R_ALIGN = np.eye(3)


# -- 10-face N-plate definition (mm) --
# Body: 200(X) x 100(Y) x 300(Z), base at z=0
# Panel +Y: 200(X) x 300(Y) x 3(Z), y=50..350, z=297..300
# Panel -Y: 200(X) x 300(Y) x 3(Z), y=-350..-50, z=297..300
FACES_6U = [
    # Body faces
    {"normal": np.array([ 1, 0, 0], dtype=float), "area": 100.0 * 300.0, "pos": np.array([ 100,    0, 150], dtype=float)},
    {"normal": np.array([-1, 0, 0], dtype=float), "area": 100.0 * 300.0, "pos": np.array([-100,    0, 150], dtype=float)},
    {"normal": np.array([0,  1, 0], dtype=float), "area": 200.0 * 300.0, "pos": np.array([   0,   50, 150], dtype=float)},
    {"normal": np.array([0, -1, 0], dtype=float), "area": 200.0 * 300.0, "pos": np.array([   0,  -50, 150], dtype=float)},
    {"normal": np.array([0, 0,  1], dtype=float), "area": 200.0 * 100.0, "pos": np.array([   0,    0, 300], dtype=float)},
    {"normal": np.array([0, 0, -1], dtype=float), "area": 200.0 * 100.0, "pos": np.array([   0,    0,   0], dtype=float)},
    # Panel +Y top/bottom
    {"normal": np.array([0, 0,  1], dtype=float), "area": 200.0 * 300.0, "pos": np.array([   0,  200, 300], dtype=float)},
    {"normal": np.array([0, 0, -1], dtype=float), "area": 200.0 * 300.0, "pos": np.array([   0,  200, 297], dtype=float)},
    # Panel -Y top/bottom
    {"normal": np.array([0, 0,  1], dtype=float), "area": 200.0 * 300.0, "pos": np.array([   0, -200, 300], dtype=float)},
    {"normal": np.array([0, 0, -1], dtype=float), "area": 200.0 * 300.0, "pos": np.array([   0, -200, 297], dtype=float)},
]


def compute_analytical_6u_nplate(v_body, sigma_n, sigma_t,
                                 temp_inf, temp_wall, m_particle,
                                 A_ref):
    """N-plate analytical drag for 6U CubeSat (no self-occlusion)."""
    v_inf = np.linalg.norm(v_body)
    v_unit = v_body / v_inf

    F_total = np.zeros(3)
    T_total = np.zeros(3)

    for face in FACES_6U:
        normal = face["normal"]
        area = face["area"]
        pos = face["pos"]
        cos_theta = np.dot(v_unit, normal)

        if cos_theta > 0:
            cn, ct = compute_coefficients_schaaf(
                cos_theta, v_inf, sigma_n, sigma_t,
                temp_inf, temp_wall, m_particle,
            )

            v_parallel = v_unit - cos_theta * normal
            v_parallel_mag = np.linalg.norm(v_parallel)
            if v_parallel_mag > 1e-10:
                tangent = v_parallel / v_parallel_mag
            else:
                tangent = np.zeros(3)

            F_normal = cn * area * normal
            F_tangential = ct * area * tangent
            F_total += F_normal + F_tangential
            T_total += np.cross(pos, F_normal + F_tangential)

    C_A = F_total[0] / A_ref
    C_S = F_total[1] / A_ref
    C_N = F_total[2] / A_ref
    Cd = np.linalg.norm(F_total) / A_ref
    return C_A, C_S, C_N, Cd


def check_orientation(mesh_stl, faces, label="6U CubeSat"):
    """Plot STL mesh overlaid with N-plate face rectangles and normals."""
    pl = pv.Plotter(window_size=[1000, 700])
    pl.add_mesh(mesh_stl, color="#B0B0B0", show_edges=True,
                edge_color="#555555", line_width=1, opacity=0.6)

    for face in faces:
        n = face["normal"]
        pos = face["pos"]
        area = face["area"]
        side = np.sqrt(area)

        plane = pv.Plane(center=pos, direction=n,
                         i_size=side, j_size=side)
        pl.add_mesh(plane, color="red", opacity=0.3, show_edges=True)
        pl.add_arrows(pos.reshape(1, 3), n.reshape(1, 3),
                      mag=50, color="blue")

    pl.add_axes(line_width=3)
    pl.add_title(label)
    pl.show()


# -- Settings --
v_inf = 7500.0
T_wall = 300.0
alt_km = 250.0
t_str = "2025-10-23T12:00:00"

sigma_list = [0, 0.25, 0.5, 0.75, 1.0]
beta_list = np.arange(-195, 195 + 15, 15)
aoa = 30
res_x = res_y = 500

r_inout = np.array([1.0, 0.0, 0.0])
r_inout = r_inout / np.linalg.norm(r_inout)

out_dir = "results/validation/6u_cubesat/"
os.makedirs(out_dir, exist_ok=True)


def main():
    reader = pv.get_reader("../models/ALIGN-6U.obj")
    base_mesh = reader.read()
    base_mesh = base_mesh.triangulate().clean()
    base_mesh = base_mesh.compute_normals(
        cell_normals=True, point_normals=False, inplace=False
    )
    lx, ly, lz = base_mesh.bounds_size
    print(f"6U mesh loaded: {lx:.1f} x {ly:.1f} x {lz:.1f}")
    A_ref = lx * lz

    base_mesh.rotate_y(180, inplace=True)

    # Apply alignment rotation if needed
    if not np.allclose(R_ALIGN, np.eye(3)):
        base_mesh.points = (R_ALIGN @ base_mesh.points.T).T
        base_mesh = base_mesh.compute_normals(
            cell_normals=True, point_normals=False, inplace=False
        )

    # Visual check
    check_orientation(base_mesh, FACES_6U,
                      "6U CubeSat - verify STL vs N-plate alignment")

    T_inf, rho, m_particle, _ = get_atmospheric_condition(t_str, alt_km)
    q_inf = 0.5 * rho * v_inf ** 2

    C_A_list, C_N_list, C_S_list = [], [], []
    error_C_A_list, error_C_N_list, error_C_S_list = [], [], []
    Torque_list, Force_list = [], []

    for sigma in sigma_list:
        C_A_sigma, C_N_sigma, C_S_sigma = [], [], []
        error_C_A_sigma, error_C_N_sigma, error_C_S_sigma = [], [], []
        torque_sigma, force_sigma = [], []

        sim_data = {
            "spec_srp": 0.2,
            "diffuse_srp": 0.6,
            "v_inf": v_inf,
            "alt_km": alt_km,
            "time_str": t_str,
            "sigma_N": sigma,
            "sigma_T": sigma,
            "T_wall": T_wall,
        }

        for beta_ang in beta_list:
            mesh = base_mesh.copy()
            mesh.rotate_y(-aoa, inplace=True)
            mesh.rotate_z(beta_ang, inplace=True)
            mesh = mesh.compute_normals(
                cell_normals=True, point_normals=False, inplace=False
            )

            t0 = time.time()
            res_prop = compute_ray_tracing_fast_optimized(
                mesh, r_inout, res_x, res_y, verbose=0
            )
            elapsed = (time.time() - t0) * 1000
            print(f"sigma={sigma:.2f} beta={beta_ang:4d}  time={elapsed:.0f} ms")

            F_drag, T_drag, _, _ = compute_ray_perturbation_step(res_prop, sim_data)

            torque_sigma.append(T_drag)
            force_sigma.append(F_drag)

            # Rotate force into body frame
            rot_a = Rotation.from_euler("y", -aoa, degrees=True)
            rot_b = Rotation.from_euler("z", beta_ang, degrees=True)
            rot_ = rot_b * rot_a
            F_body = rot_.as_matrix().T @ F_drag

            C_A = F_body[0] / (q_inf * A_ref)
            C_S = -F_body[1] / (q_inf * A_ref)
            C_N = -F_body[2] / (q_inf * A_ref)

            C_A_sigma.append(C_A)
            C_S_sigma.append(C_S)
            C_N_sigma.append(C_N)

            # Analytical N-plate (no self-occlusion)
            v_body = rot_.as_matrix().T @ (r_inout * v_inf)
            ca, cs, cn, _ = compute_analytical_6u_nplate(
                v_body, sigma, sigma,
                T_inf, T_wall, m_particle, A_ref,
            )
            c_t = np.abs(cn) + np.abs(ca) + np.abs(cs)
            if c_t > 1e-12:
                error_C_A_sigma.append(np.abs(C_A - ca) / c_t * 100)
                error_C_N_sigma.append(np.abs(C_N + cn) / c_t * 100)
                error_C_S_sigma.append(np.abs(C_S + cs) / c_t * 100)
            else:
                error_C_A_sigma.append(0.0)
                error_C_N_sigma.append(0.0)
                error_C_S_sigma.append(0.0)

            print(f"  RT:  C_A={C_A:.4f}  C_S={C_S:.4f}  C_N={C_N:.4f}")
            print(f"  NP:  C_A={ca:.4f}   C_S={cs:.4f}   C_N={cn:.4f}")

        C_A_list.append(C_A_sigma)
        C_N_list.append(C_N_sigma)
        C_S_list.append(C_S_sigma)
        error_C_A_list.append(error_C_A_sigma)
        error_C_N_list.append(error_C_N_sigma)
        error_C_S_list.append(error_C_S_sigma)
        Torque_list.append(torque_sigma)
        Force_list.append(force_sigma)

    # Analytical curves (dense sampling for smooth lines)
    beta_array = np.linspace(np.min(beta_list), np.max(beta_list), 200)
    C_A_analytic, C_S_analytic, C_N_analytic = [], [], []

    for sigma in sigma_list:
        ca_arr, cs_arr, cn_arr = [], [], []
        for beta_ang in beta_array:
            rot_a = Rotation.from_euler("y", aoa, degrees=True)
            rot_b = Rotation.from_euler("z", beta_ang, degrees=True)
            rot_ = rot_b * rot_a
            v_body = rot_.as_matrix().T @ (r_inout * v_inf)
            ca, cs, cn, _ = compute_analytical_6u_nplate(
                v_body, sigma, sigma,
                T_inf, T_wall, m_particle, A_ref,
            )
            ca_arr.append(ca)
            cs_arr.append(-cs)
            cn_arr.append(cn)

        C_A_analytic.append(ca_arr)
        C_S_analytic.append(cs_arr)
        C_N_analytic.append(cn_arr)

    # Plots
    tag = f"6u_cubesat_res_{res_x}"

    show_torque_drag_per_angle(
        beta_list, sigma_list, Torque_list,
        os.path.join(out_dir, f"torque_{tag}.png"),
        title_name="Torque on 6U CubeSat (deployed panels)",
        x_ticks=beta_list,
    )
    show_force_drag_per_angle(
        beta_list, sigma_list, Force_list,
        os.path.join(out_dir, f"force_{tag}.png"),
        title_name="Force on 6U CubeSat (deployed panels)",
        x_ticks=beta_list,
    )
    show_local_coefficient_per_angle(
        beta_list, beta_array,
        C_A_analytic, C_S_analytic, C_N_analytic,
        C_A_list, C_S_list, C_N_list, sigma_list,
        os.path.join(out_dir, f"aerodynamics_{tag}.png"),
        "6U CubeSat: Ray-tracing vs N-plate (no occlusion)",
        x_ticks=beta_list,
    )
    show_error_local_coefficient_per_angle(
        beta_list, error_C_A_list, error_C_S_list, error_C_N_list, sigma_list,
        os.path.join(out_dir, f"error_aerodynamics_{tag}.png"),
        title_name="6U CubeSat: Ray-tracing vs N-plate error",
        x_ticks=beta_list,
    )
    plt.show()


if __name__ == "__main__":
    main()
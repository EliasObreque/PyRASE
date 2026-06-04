"""
6U CubeSat drag validation: ray-tracing (PyRASE) vs analytical N-plate.
Uses PyVista PolyData geometry (pv.Cube) matching the N-plate face definitions
exactly. This is the controlled experiment: any difference between ray-tracing
and N-plate is due to self-occlusion only.

Created by Elias Obreque
"""
import time
import os
import numpy as np
import pyvista as pv
from matplotlib import pyplot as plt
from scipy.spatial.transform import Rotation
from models.satellite_geometries import get_sat

from core.monitor import (
    show_local_coefficient_per_angle,
    show_error_local_coefficient_per_angle,
    show_torque_drag_per_angle,
    show_force_drag_per_angle,
    show_ray_tracing_fast
)
from core.optimal_ray_tracing import compute_ray_tracing_fast_optimized
from core.compute_perturbation_data import compute_ray_perturbation_step
from core.drag_models import compute_coefficients_schaaf, get_atmospheric_condition

thick = 4
pw = 192  # panel width X
pl = 300  # panel length Y
pz = 300 - thick * 0.5  # panel center Z = 298

FACES_6U = [
    # Body faces (200 x 100 x 300, center at z=150)
    {"normal": np.array([ 1, 0, 0], dtype=float), "area": 100.0 * 300.0, "pos": np.array([ 100,    0, 150], dtype=float)},
    {"normal": np.array([-1, 0, 0], dtype=float), "area": 100.0 * 300.0, "pos": np.array([-100,    0, 150], dtype=float)},
    {"normal": np.array([0,  1, 0], dtype=float), "area": 200.0 * 300.0, "pos": np.array([   0,   50, 150], dtype=float)},
    {"normal": np.array([0, -1, 0], dtype=float), "area": 200.0 * 300.0, "pos": np.array([   0,  -50, 150], dtype=float)},
    {"normal": np.array([0, 0,  1], dtype=float), "area": 200.0 * 100.0, "pos": np.array([   0,    0, 300], dtype=float)},
    {"normal": np.array([0, 0, -1], dtype=float), "area": 200.0 * 100.0, "pos": np.array([   0,    0,   0], dtype=float)},
    # Panel +Y top/bottom (192 x 300 x 4, center y=200, z=298)
    {"normal": np.array([0, 0,  1], dtype=float), "area": pw * pl,       "pos": np.array([   0,  200, 300],       dtype=float)},
    {"normal": np.array([0, 0, -1], dtype=float), "area": pw * pl,       "pos": np.array([   0,  200, 300-thick], dtype=float)},
    # Panel +Y edges
    {"normal": np.array([ 1, 0, 0], dtype=float), "area": thick * pl,    "pos": np.array([ pw/2, 200, pz], dtype=float)},
    {"normal": np.array([-1, 0, 0], dtype=float), "area": thick * pl,    "pos": np.array([-pw/2, 200, pz], dtype=float)},
    {"normal": np.array([0,  1, 0], dtype=float), "area": pw * thick,    "pos": np.array([   0,  350, pz], dtype=float)},
    {"normal": np.array([0, -1, 0], dtype=float), "area": pw * thick,    "pos": np.array([   0,   50, pz], dtype=float)},
    # Panel -Y top/bottom (192 x 300 x 4, center y=-200, z=298)
    {"normal": np.array([0, 0,  1], dtype=float), "area": pw * pl,       "pos": np.array([   0, -200, 300],       dtype=float)},
    {"normal": np.array([0, 0, -1], dtype=float), "area": pw * pl,       "pos": np.array([   0, -200, 300-thick], dtype=float)},
    # Panel -Y edges
    {"normal": np.array([ 1, 0, 0], dtype=float), "area": thick * pl,    "pos": np.array([ pw/2,-200, pz], dtype=float)},
    {"normal": np.array([-1, 0, 0], dtype=float), "area": thick * pl,    "pos": np.array([-pw/2,-200, pz], dtype=float)},
    {"normal": np.array([0,  1, 0], dtype=float), "area": pw * thick,    "pos": np.array([   0,  -50, pz], dtype=float)},
    {"normal": np.array([0, -1, 0], dtype=float), "area": pw * thick,    "pos": np.array([   0, -350, pz], dtype=float)},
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


# -- Settings --
v_inf = 7500.0
T_wall = 300.0
alt_km = 250.0
t_str = "2015-01-19 00:00:00"

sigma_list = [0, 0.25, 0.5, 0.75, 1.0]
beta_list = np.arange(-90, 90 + 15, 15)
aoa = 0
res_x = res_y = 1000

r_inout = np.array([1.0, 0.0, 0.0])
r_inout = r_inout / np.linalg.norm(r_inout)

out_dir = "results/validation/6u_cubesat_box/"
os.makedirs(out_dir, exist_ok=True)


def main():
    base_mesh, meta_data = get_sat("6u_deploy")
    lx, ly, lz = base_mesh.bounds_size
    A_ref = lx * lz

    T_inf, rho, m_particle, _ = get_atmospheric_condition(t_str, alt_km)
    q_inf = 0.5 * rho * v_inf ** 2

    C_A_list, C_N_list, C_S_list = [], [], []
    error_C_A_list, error_C_N_list, error_C_S_list = [], [], []
    Torque_list, Force_list = [], []
    show_first = True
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

            if show_first:
                show_ray_tracing_fast(mesh, res_prop, filename="", show_mesh=True, save_3d=False)
                print(f"Area: {np.sum(res_prop.get('area_proj', A_ref))}")
                show_first = False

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
    tag = f"6u_cubesat_box_res_{res_x}"

    show_torque_drag_per_angle(
        beta_list, sigma_list, Torque_list,
        os.path.join(out_dir, f"torque_{tag}.png"),
        title_name="Torque on 6U CubeSat PolyData (deployed panels)",
        x_ticks=beta_list,
    )
    show_force_drag_per_angle(
        beta_list, sigma_list, Force_list,
        os.path.join(out_dir, f"force_{tag}.png"),
        title_name="Force on 6U CubeSat PolyData (deployed panels)",
        x_ticks=beta_list,
    )
    show_local_coefficient_per_angle(
        beta_list, beta_array,
        C_A_analytic, C_S_analytic, C_N_analytic,
        C_A_list, C_S_list, C_N_list, sigma_list,
        os.path.join(out_dir, f"aerodynamics_{tag}.png"),
        "6U CubeSat PolyData: Ray-tracing vs N-plate (no occlusion)",
        x_ticks=beta_list,
    )
    show_error_local_coefficient_per_angle(
        beta_list, error_C_A_list, error_C_S_list, error_C_N_list, sigma_list,
        os.path.join(out_dir, f"error_aerodynamics_{tag}.png"),
        title_name="6U CubeSat PolyData: Ray-tracing vs N-plate error",
        x_ticks=beta_list,
    )
    plt.show()


if __name__ == "__main__":
    main()
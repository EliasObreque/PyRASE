"""
Created by Elias Obreque
Date: 01/10/2025
email: els.obrq@gmail.com
"""
import time
import numpy as np

import pyvista as pv
from matplotlib import pyplot as plt
from scipy.spatial.transform import Rotation
from core.monitor import (show_ray_tracing_fast, show_local_coefficient_per_angle,
                          show_error_local_coefficient_per_angle, show_torque_drag_per_angle, show_force_drag_per_angle)
from core.optimal_ray_tracing import compute_ray_tracing_fast_optimized
from core.compute_perturbation_data import ensure_mesh_resolution, compute_drag_cell_based, compute_ray_perturbation_step
from core.drag_models import compute_analytical_prism_coefficients, get_atmospheric_condition


T_wall = 300

t = "2025-10-23T12:00:00" # time(UTC)
mu = 398600.4418  # km³/s² (Earth's gravitational parameter)
R_earth = 6371  # km (mean radius)

alt_km = 250  # km
v_inf = np.sqrt(mu / (R_earth + alt_km)) * 1000.0

T_inf, rho, m_particle, R_specific = get_atmospheric_condition(t, alt_km)
q_inf = 0.5 * rho * v_inf ** 2

sigma_list = [0, 0.25, 0.5, 0.75, 1.0]
beta_list = np.arange(-0, 180+15, 15)
lx, ly, lz = 3, 1, 2
aoa = 30
#0, 15, 30, 45, 60, 75, 77.5,
res_x = res_y = 500
A_ref = 2
C_A_list = []
C_N_list = []
C_S_list = []

r_inout = np.array([1, 0, 0])
r_inout = r_inout / np.linalg.norm(r_inout)

error_C_A_list = []
error_C_N_list = []
error_C_S_list = []

Torque_list = []
Force_list = []

Area_list = []

for sigma in sigma_list:
    C_A_sigma = []
    C_N_sigma = []
    C_S_sigma = []
    error_C_A_sigma = []
    error_C_N_sigma = []
    error_C_S_sigma = []
    sigma_N, sigma_T = sigma, sigma
    torque_sigma= []
    force_sigma = []
    ca_match_sigma = []
    cn_match_sigma = []
    cs_match_sigma = []
    cd_ana_sigma = []
    cd_rt_sigma = []

    # New approach: cell-based drag reads the simulation parameters from sim_data
    sim_data = {
        "spec_srp": 0.2,  # Mostly diffuse reflection (typical for spacecraft)
        "diffuse_srp": 0.6,  # 60% diffuse
        "v_inf": v_inf,
        "alt_km": alt_km,
        "time_str": t,
        "sigma_N": sigma_N,
        "sigma_T": sigma_T,
        "T_wall": T_wall,
        "T_inf": T_inf,
    }

    Area_list = []
    for beta_ang in beta_list:
        mesh = pv.Cube(x_length=lx, y_length=ly, z_length=lz)
        mesh = mesh.triangulate().clean()
        # ROTATION
        mesh.rotate_y(-aoa, inplace=True)
        mesh.rotate_z(beta_ang, inplace=True)

        # New approach: refine the mesh so every cell is smaller than a ray-tracing
        # pixel, enabling cell-based drag with the true cell areas.
        # mesh = ensure_mesh_resolution(mesh, res_x, res_y)
        com_m = mesh.center

        t0 = time.time()
        res_prop = compute_ray_tracing_fast_optimized(mesh, r_inout, res_x, res_y, verbose=0)
        # print("time ms:", (time.time() - t0) * 1000)

        # show_ray_tracing_fast(mesh, res_prop, filename="", show_mesh=True, save_3d=False)

        Area_r = res_prop['area_proj']
        Area_list.append(Area_r.sum())
        # print(f"Angle: {beta_ang}", Area_list[-1])

        # New approach: cell-based free-molecular drag using real mesh cell areas
        # (avoids the grazing-angle singularity of the pixel-projected area).
        # F_drag_total, T_drag_total, F_d, T_d = compute_drag_cell_based(
        #     mesh, res_prop, sim_data, com_m=com_m
        # )

        F_drag_total, T_drag_total, F_srp_total, T_srp_total = compute_ray_perturbation_step(res_prop, sim_data)

        torque_sigma.append(T_drag_total)
        force_sigma.append(F_drag_total)
        # Drag coefficient from ray tracing
        Cd_raytraced = np.linalg.norm(F_drag_total) / (q_inf * A_ref)

        # projection
        rot_a = Rotation.from_euler('y', -aoa, degrees=True)
        rot_b = Rotation.from_euler('z', beta_ang, degrees=True)
        rot_ = rot_b * rot_a

        F_drag_total_ans = rot_.as_matrix().T @ F_drag_total

        C_A = F_drag_total_ans[0] / (q_inf * A_ref)
        C_S = -F_drag_total_ans[1] / (q_inf * A_ref)
        C_N = -F_drag_total_ans[2] / (q_inf * A_ref)

        C_A_sigma.append(C_A)
        C_N_sigma.append(C_N)
        C_S_sigma.append(C_S)

        v_body = rot_.as_matrix().T @ (r_inout * v_inf)
        ca, cs, cn, cd_ana = compute_analytical_prism_coefficients(
            lx, ly, lz, v_body, sigma, sigma,
            T_inf, T_wall, m_particle, A_ref
        )
        # Store matched analytical coefficients; errors are computed after
        # the sweep using peak-magnitude normalization (see below).
        ca_match_sigma.append(ca)
        cn_match_sigma.append(cn)
        cs_match_sigma.append(cs)
        cd_ana_sigma.append(cd_ana)
        cd_rt_sigma.append(Cd_raytraced)

        # print("=" * 60)
        # print("VALIDATION RESULTS")
        # print("=" * 60)
        # print(f"Drag Force [N]:")
        # print(f"  Ray-traced:  {F_drag_total} - {Cd_raytraced}")
        # print("=" * 60)
        # print("Drag coefficients:")
        # print(f"  Drag Coefficients:  {C_A}")
        # print(f"  Lift Coefficients:  {C_N}")
        # print("=" * 60)

    # --- Error metric: peak-magnitude (norm-inf) normalization ---
    # Each residual is normalized by the peak magnitude of that analytical
    # coefficient over the beta sweep, not by its local value. This keeps a
    # percentage scale while avoiding the divide-by-zero blow-up produced by a
    # per-angle denominator wherever a coefficient crosses zero.
    C_A_arr = np.array(C_A_sigma)
    C_N_arr = np.array(C_N_sigma)
    C_S_arr = np.array(C_S_sigma)
    ca_arr = np.array(ca_match_sigma)
    cn_arr = np.array(cn_match_sigma)
    cs_arr = np.array(cs_match_sigma)
    eps = 1e-12
    peak_a = np.max(np.abs(ca_arr)) + eps
    peak_n = np.max(np.abs(cn_arr)) + eps
    peak_s = np.max(np.abs(cs_arr)) + eps

    print(f"peaks: Ca: {peak_a:.3f}  Cn: {peak_n:.3f}  Cs: {peak_s:.3f}")
    error_C_A_sigma = (np.abs(C_A_arr - ca_arr) / peak_a * 100).tolist()
    error_C_N_sigma = (np.abs(C_N_arr + cn_arr) / peak_n * 100).tolist()
    error_C_S_sigma = (np.abs(C_S_arr + cs_arr) / peak_s * 100).tolist()

    # Total drag-coefficient error (magnitude, never crosses zero -> plain %).
    cd_rt_arr = np.array(cd_rt_sigma)
    cd_ana_arr = np.array(cd_ana_sigma)
    error_cd_sigma = np.abs(cd_rt_arr - cd_ana_arr) / (np.abs(cd_ana_arr) + eps) * 100

    print(f"[sigma={sigma}] max error %  |  "
          f"C_A={max(error_C_A_sigma):.3f}  C_N={max(error_C_N_sigma):.3f}  "
          f"C_S={max(error_C_S_sigma):.3f}  |  Cd(total)={error_cd_sigma.max():.3f}"
          f"C_A_min={min(error_C_A_sigma):.3f}  C_N_min={min(error_C_N_sigma):.3f}"
          f"C_S_min={min(error_C_S_sigma):.3f} | Cd(total)_min={error_cd_sigma.min():.3f}"
          f"C_A_mean={np.mean(error_C_A_sigma):.3f}  C_N_mean={np.mean(error_C_N_sigma):.3f}"
          f"C_S_mean={np.mean(error_C_S_sigma):.3f} | Cd(total)_mean={error_cd_sigma.mean():.3f}"
          )

    C_A_list.append(C_A_sigma)
    C_N_list.append(C_N_sigma)
    C_S_list.append(C_S_sigma)

    error_C_A_list.append(error_C_A_sigma)
    error_C_N_list.append(error_C_N_sigma)
    error_C_S_list.append(error_C_S_sigma)

    Torque_list.append(torque_sigma)
    Force_list.append(force_sigma)

# Analytical calculation
C_A_sigma_analytic = []
C_S_sigma_analytic = []
C_N_sigma_analytic = []

# Analytical computation
print("\nComputing Analytical Solutions...")

beta_array = np.linspace(np.min(beta_list), np.max(beta_list), 100)
for sigma in sigma_list:
    C_A_ana, C_S_ana, C_N_ana = [], [], []
    print(f"\n  sigma = {sigma:.1f}")

    for beta_ang in beta_array:
        rot_a = Rotation.from_euler('y', aoa, degrees=True)
        rot_b = Rotation.from_euler('z', beta_ang, degrees=True)
        rot_ = rot_b * rot_a
        v_body = rot_.as_matrix().T @ (r_inout * v_inf)
        C_A, C_S, C_N, _ = compute_analytical_prism_coefficients(
            lx, ly, lz, v_body, sigma, sigma,
            T_inf, T_wall, m_particle, A_ref=A_ref
        )

        # Scale by q_inf to match ray tracing
        C_A_ana.append(C_A)
        C_S_ana.append(-C_S)
        C_N_ana.append(C_N)

        # print(f"    beta={beta_ang:3.0f}°: C_A={C_A:7.4f}, C_S={C_S:7.4f}, C_N={C_N:7.4f}")

    C_A_sigma_analytic.append(C_A_ana)
    C_S_sigma_analytic.append(C_S_ana)
    C_N_sigma_analytic.append(C_N_ana)


# VISUALIZATION

# error_Area_list = np.abs(np.array(Area_list) - 1)/ 1 * 100
# plt.figure()
# plt.plot(aoa_list, Area_list)
# plt.show()



show_torque_drag_per_angle(beta_list, sigma_list, Torque_list, f'results/torque_rect_aerodynamics_res_{res_x}.png',
                               title_name="Torque on rectangular prism",
                               x_ticks=beta_list)

show_force_drag_per_angle(beta_list, sigma_list, Force_list, f'results/force_rect_aerodynamics_res_{res_x}.png',
                               title_name="Force on rectangular prism",
                               x_ticks=beta_list)

show_local_coefficient_per_angle(beta_list, beta_array,
                                 C_A_sigma_analytic, C_S_sigma_analytic, C_N_sigma_analytic,
                                 C_A_list, C_S_list, C_N_list, sigma_list,
                                 f'results/rect_aerodynamics_{res_x}.png',
                        'Rarefied Aerodynamics of a Rectangular Prism',
                                 x_ticks=beta_list)


show_error_local_coefficient_per_angle(beta_list, error_C_A_list, error_C_S_list, error_C_N_list, sigma_list,
                                           f'results/error_rect_aerodynamics_res_{res_x}.png',
                                       title_name='Rarefied Aerodynamics error of a Rectangular Prism',
                                       x_ticks=beta_list)
# -*- coding: utf-8 -*-
"""
Created on Wed Oct 15 15:21:07 2025

@author: mndc5
"""

import pickle
from tqdm import tqdm
import pyvista as pv
import numpy as np
import matplotlib.pyplot as plt
from core.sphere_points_test import halton_sphere,pitch_sweep, yaw_sweep
from core.compute_perturbation_data import compute_ann_data
from core.monitor import show_ray_tracing_fast
from core.optimal_ray_tracing import compute_ray_tracing_fast_optimized


# MESH
reader = pv.get_reader("./models/Aqua+(B).stl")
mesh = reader.read()
mesh.triangulate()
mesh.rotate_y(180, inplace=True)
MESH_SCALE = 1e-0 # m, km, mm, cm
lx, ly, lz = mesh.bounds_size
print(f"Mesh size: {lx:.2f} x {ly:.2f} x {lz:.2f} m")
mesh.points *= MESH_SCALE
# pl = pv.Plotter()
# _ = pl.add_mesh(mesh, show_edges=True)
# _ = pl.show_grid()
# pl.add_axes()
# pl.show()

# thickness = 1# 0.1  # 1 cm,
# mesh_box = pv.Box(bounds=(-0.5, 0.5, -0.5, 0.5, -thickness/2, thickness/2))
# MESH_SCALE = 1e0
# mesh_box = mesh_box.triangulate()
# lx, ly, lz = mesh_box.bounds_size
# mesh_box.points *= MESH_SCALE

# picture
res_x = 1000
res_y = 1000
# Sphere samples
N_SAMPLE = 50000

MANUL_VECTOR = False

if MANUL_VECTOR is False:
    sphere_vectors = halton_sphere(N_SAMPLE)
else:
    target_angles, sphere_vectors = pitch_sweep(n_points=500, center_deg=00, pitch_range_deg=180.0)
    # target_angles, sphere_vectors = yaw_sweep(n_points=100, yaw_range_deg=180.0)


OUT_FILENAME = f"./results/data/aqua_b_data_{res_y}_sample_{N_SAMPLE}"

A_ref = (lx*ly + ly*lz + lz*lz) / 3
data_mesh = {}
alt_km = 400.0
v_inf =  np.sqrt(398600.4 / (6371 + alt_km)) * 1000.0
sim_data = {
    "spec_srp": 0.2,           # Mostly diffuse reflection (typical for spacecraft)
    "diffuse_srp": 0.6,        # 60% diffuse
    "v_inf": v_inf,       # Orbital velocity at ~400 km altitude [m/s]
    "alt_km": alt_km,       # ISS altitude [km]
    "time_str": "2025-10-23T12:00:00",
    "sigma_N":0.8,       # Nearly complete accommodation $ Case baseline: σ_N = 0.93, σ_T = 0.93 (fully diffuse, comparable con Doornbos/Siemes)
    "sigma_T":0.5,       # High tangential accommodation Case refine: σ_N = 0.85, σ_T = 0.5 (realistic)
    "T_wall": 300.0,       # Average spacecraft surface temp [K]
    "A_ref": A_ref,          # Reference area (e.g., cross-sectional) [m²]
    "lx": lx,
    "ly": ly,
    "lz": lz
}


FORCE = True

data_mesh = compute_ann_data(mesh, sphere_vectors, sim_data, OUT_FILENAME, FORCE, res_x=res_x, res_y=res_y,
                             save_analytical=False, show_first=False, force_area=False,
                             up_ref=np.array([0.0, 1.0, 0.0]))

if MANUL_VECTOR:
    # plots: body-axis drag coefficients vs pitch angle (deg)
    target_angles = np.asarray(target_angles, dtype=float)
    ca_model = np.asarray(data_mesh.get("CA_model", []), dtype=float)
    cn_model = np.asarray(data_mesh.get("CN_model", []), dtype=float)
    cs_model = np.asarray(data_mesh.get("CS_model", []), dtype=float)

    n = target_angles.size
    if ca_model.size != n or cn_model.size != n or cs_model.size != n:
        raise ValueError(
            f"Length mismatch: target_angles={n} vs "
            f"CA_model={ca_model.size}, CN_model={cn_model.size}, CS_model={cs_model.size}. "
            "Expected one sample per pitch angle."
        )

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(target_angles, ca_model, linewidth=2.0, label=r"$C_X$ (model)")
    ax.plot(target_angles, cs_model, linewidth=2.0, label=r"$C_Y$ (model)")
    ax.plot(target_angles, cn_model, linewidth=2.0, label=r"$C_Z$ (model)")
    ax.set_xlabel("Pitch angle (deg)")
    ax.set_ylabel(r"Drag coefficients $C_A$, $C_N$, $C_S$ (-)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{OUT_FILENAME}_CA_CN_CS_vs_pitch.png", dpi=300, bbox_inches="tight")

    # C_D: force parallel to velocity; C_L: signed perpendicular component on pitch-plane lift axis
    # (lift axis = e_x × v_hat so it stays ⊥ v and matches pitch sweeps about body X)
    sim = data_mesh.get("sim_data", {})
    q_inf = float(sim["q_inf"])
    a_ref = A_ref
    F_drag = np.asarray(data_mesh["F_drag"], dtype=float)
    v_dirs = np.asarray(sphere_vectors, dtype=float)
    if F_drag.shape[0] != n or v_dirs.shape[0] != n:
        raise ValueError(
            f"Length mismatch for CD/CL plot: pitch/F rows={n}, "
            f"F_drag={F_drag.shape[0]}, sphere_vectors={v_dirs.shape[0]}."
        )

    c_d_flow = np.array(data_mesh["Cd_model"]) * A_ref
    c_l_flow = np.array(data_mesh["Cl_model"]) * A_ref


    fig2, ax2 = plt.subplots(figsize=(8, 4.5))
    ax2.plot(target_angles, c_d_flow, linewidth=2.0,
             label=r"$C_D$ ($\parallel$ to $\mathbf{v}$)")
    ax2.plot(target_angles, c_l_flow, linewidth=2.0,
             label=r"$C_L$ ($\perp$ to $\mathbf{v}$)")
    ax2.set_xlabel("Pitch angle (deg)")
    ax2.set_ylabel(r"$C_D$, $C_L$ from $\mathbf{F}_{\mathrm{drag}}$ (-)")
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    fig2.tight_layout()
    fig2.savefig(f"{OUT_FILENAME}_CD_CL_vs_pitch.png", dpi=300, bbox_inches="tight")

    cd_wind = np.zeros(n)
    cl_wind = np.zeros(n)

    for i in range(n):
        th = np.radians(target_angles[i])
        c, s = np.cos(th), np.sin(th)
        # Rx(-theta): inverse pitch rotation
        Rx_inv = np.array([[1, 0, 0],
                           [0, c, s],
                           [0, -s, c]])
        F_wind = Rx_inv @ F_drag[i]
        cd_wind[i] = -F_wind[2] / (q_inf * a_ref)
        cl_wind[i] = F_wind[1] / (q_inf * a_ref)

    fig3, ax3 = plt.subplots(figsize=(8, 4.5))
    ax3.plot(target_angles, cd_wind, linewidth=2.0,
             label=r"$C_D$ (wind frame)")
    ax3.plot(target_angles, cl_wind, linewidth=2.0,
             label=r"$C_L$ (wind frame)")
    ax3.set_xlabel("Pitch angle (deg)")
    ax3.set_ylabel(r"$C_D$, $C_L$ (-)")
    ax3.grid(True, alpha=0.3)
    ax3.legend()
    fig3.tight_layout()
    fig3.savefig(f"{OUT_FILENAME}_CD_CL_wind_frame.png", dpi=300, bbox_inches="tight")
    plt.show()


print("Process finished...")
    
    

    
    
    
    
    
    
    
    
    
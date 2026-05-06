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
from core.sphere_points_test import halton_sphere,pitch_sweep
from core.compute_perturbation_data import compute_ann_data
from core.monitor import show_ray_tracing_fast
from core.optimal_ray_tracing import compute_ray_tracing_fast_optimized


# MESH
reader = pv.get_reader("./models/GRACE-FO.stl")
mesh = reader.read()
# mesh.rotate_y(90, inplace=True)
MESH_SCALE = 1e-0 # m, km, mm, cm
lx, ly, lz = mesh.bounds_size
mesh.points *= MESH_SCALE
pl = pv.Plotter()
_ = pl.add_mesh(mesh, show_edges=True)
_ = pl.show_grid()
# pl.show()

# picture
res_x = 500
res_y = 500
# Sphere samples
N_SAMPLE = 10000

MANUL_VECTOR = True

if MANUL_VECTOR is False:
    sphere_vectors = halton_sphere(N_SAMPLE)
else:
    pitch_angles, sphere_vectors = pitch_sweep(n_points=200, pitch_range_deg=90.0)

OUT_FILENAME = f"./results/data/aqua_b_data_{res_y}_sample_{N_SAMPLE}"

A_ref = 1. #(lx*ly + ly*lz + lz*lz) / 3
data_mesh = {}

sim_data = {
    "spec_srp": 0.2,           # Mostly diffuse reflection (typical for spacecraft)
    "diffuse_srp": 0.6,        # 60% diffuse
    "v_inf": 7800.0,       # Orbital velocity at ~400 km altitude [m/s]
    "alt_km": 400.0,       # ISS altitude [km]
    "time_str": "2025-10-23T12:00:00",
    "sigma_N": 0.93,       # Nearly complete accommodation $ Case baseline: σ_N = 0.93, σ_T = 0.93 (fully diffuse, comparable con Doornbos/Siemes)
    "sigma_T": 0.93,       # High tangential accommodation Case refine: σ_N = 0.85, σ_T = 0.5 (realistic)
    "T_wall": 300.0,       # Average spacecraft surface temp [K]
    "A_ref": A_ref,          # Reference area (e.g., cross-sectional) [m²]
    "lx": lx,
    "ly": ly,
    "lz": lz
}


FORCE = True

data_mesh = compute_ann_data(mesh, sphere_vectors, sim_data, OUT_FILENAME, FORCE,
                             save_analytical=False)

if MANUL_VECTOR:
    # plots: body-axis drag coefficients vs pitch angle (deg)
    pitch_angles = np.asarray(pitch_angles, dtype=float)
    ca_model = np.asarray(data_mesh.get("CA_model", []), dtype=float)
    cn_model = np.asarray(data_mesh.get("CN_model", []), dtype=float)
    cs_model = np.asarray(data_mesh.get("CS_model", []), dtype=float)

    n = pitch_angles.size
    if ca_model.size != n or cn_model.size != n or cs_model.size != n:
        raise ValueError(
            f"Length mismatch: pitch_angles={n} vs "
            f"CA_model={ca_model.size}, CN_model={cn_model.size}, CS_model={cs_model.size}. "
            "Expected one sample per pitch angle."
        )

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(pitch_angles, ca_model, linewidth=2.0, label=r"$C_A$ (model)")
    ax.plot(pitch_angles, cn_model, linewidth=2.0, label=r"$C_N$ (model)")
    ax.plot(pitch_angles, cs_model, linewidth=2.0, label=r"$C_S$ (model)")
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
    v_hat = v_dirs / np.linalg.norm(v_dirs, axis=1, keepdims=True)
    f_parallel = np.sum(F_drag * v_hat, axis=1)
    f_perp = F_drag - f_parallel[:, np.newaxis] * v_hat
    c_d_flow = f_parallel / (q_inf * a_ref)
    ref_axis = np.array([1.0, 0.0, 0.0])
    lift_hat = np.cross(ref_axis, v_hat)
    norm_l = np.linalg.norm(lift_hat, axis=1, keepdims=True)
    lift_hat = np.divide(lift_hat, norm_l, out=np.zeros_like(lift_hat), where=norm_l > 1e-15)
    c_l_flow = np.sum(f_perp * lift_hat, axis=1) / (q_inf * a_ref)

    fig2, ax2 = plt.subplots(figsize=(8, 4.5))
    ax2.plot(pitch_angles, c_d_flow, linewidth=2.0,
             label=r"$C_D$ ($\parallel$ to $\mathbf{v}$)")
    ax2.plot(pitch_angles, c_l_flow, linewidth=2.0,
             label=r"$C_L$ ($\perp$ to $\mathbf{v}$)")
    ax2.set_xlabel("Pitch angle (deg)")
    ax2.set_ylabel(r"$C_D$, $C_L$ from $\mathbf{F}_{\mathrm{drag}}$ (-)")
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    fig2.tight_layout()
    fig2.savefig(f"{OUT_FILENAME}_CD_CL_vs_pitch.png", dpi=300, bbox_inches="tight")

    plt.show()


print("Process finished...")
    
    

    
    
    
    
    
    
    
    
    
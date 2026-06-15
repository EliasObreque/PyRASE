# -*- coding: utf-8 -*-
"""
Resolution convergence check for Aqua B before relaunching the 24h job.
Runs the SAME pipeline (compute_ann_data) on a small fixed set of directions
at several resolutions and reports the error of each vs res=1000 (reference).
Run inside an interactive session: cpushell 30
"""

import numpy as np
import pyvista as pv

from core.sphere_points_test import halton_sphere
from core.compute_perturbation_data import compute_ann_data

# --- mesh: identical load to create_training_data_stl.py ---
reader = pv.get_reader("./models/Aqua+(B).stl")
mesh = reader.read()
mesh.triangulate()
mesh.rotate_y(180, inplace=True)
MESH_SCALE = 1e-0
lx, ly, lz = mesh.bounds_size
mesh.points *= MESH_SCALE
print(f"Mesh size: {lx:.2f} x {ly:.2f} x {lz:.2f} m")

# --- fixed direction set, shared across all resolutions ---
N_CHECK = 30
dirs = halton_sphere(N_CHECK)

A_ref = (lx * ly + ly * lz + lz * lz) / 3
alt_km = 500.0
v_inf = np.sqrt(398600.4 / (6371 + alt_km)) * 1000.0
sim_data = {
    "spec_srp": 0.2,
    "diffuse_srp": 0.6,
    "v_inf": v_inf,
    "alt_km": alt_km,
    "time_str": "2025-10-23T12:00:00",
    "sigma_N": 0.8,
    "sigma_T": 0.5,
    "T_wall": 300.0,
    "A_ref": A_ref,
    "lx": lx, "ly": ly, "lz": lz,
}

RESOLUTIONS = [500, 750, 1000]

results = {}
for res in RESOLUTIONS:
    out = f"./results/data/_convtest_res{res}"
    dm = compute_ann_data(mesh, dirs, sim_data, out, True,
                          res_x=res, res_y=res,
                          save_analytical=False, show_first=False,
                          force_area=False, up_ref=np.array([0.0, 1.0, 0.0]))
    results[res] = {
        "F_drag": np.asarray(dm["F_drag"], dtype=float),
        "T_drag": np.asarray(dm["T_drag"], dtype=float),
        "F_srp": np.asarray(dm["F_srp"], dtype=float),
        "T_srp": np.asarray(dm["T_srp"], dtype=float),
    }

ref = results[1000]


def rel_vec_error(test, refv, floor_frac=0.01):
    # per-direction ||x - x_ref|| / ||x_ref||, ignoring near-zero refs
    num = np.linalg.norm(test - refv, axis=1)
    den = np.linalg.norm(refv, axis=1)
    floor = floor_frac * np.max(den)
    keep = den > floor
    return num[keep] / den[keep], keep.sum()


print("\n" + "=" * 64)
print(f"Convergence vs res=1000  ({N_CHECK} directions, Aqua B)")
print("=" * 64)
for key in ["F_drag", "T_drag", "F_srp", "T_srp"]:
    print(f"\n{key}:")
    for res in RESOLUTIONS:
        if res == 1000:
            continue
        err, n = rel_vec_error(results[res][key], ref[key])
        print(f"  res {res:>4}:  median {np.median(err)*100:6.2f}%   "
              f"max {np.max(err)*100:6.2f}%   (over {n} dirs)")

print("\nDecision rule: if res 500 stays under ~1-2% median and max on")
print("F_drag AND T_drag, 500 is safe -> keep 50k samples, ~6h run.")
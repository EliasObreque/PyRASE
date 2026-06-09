"""
Created by Elias Obreque
Date: 09/06/2026
email: els.obrq@gmail.com
"""
import numpy as np
import sys
sys.path.insert(0, '.')
from core.ann_tools import load_ann_models, ann_predict_force
from core.drag_models import compute_analytical_nplate_step, get_atmospheric_condition
from core.compute_perturbation_data import compute_ray_perturbation_step
from core.optimal_ray_tracing import compute_ray_tracing_fast_optimized
from models.satellite_geometries import get_sat

mesh, meta = get_sat("6u_deploy")
mesh_m = mesh.copy()
mesh_m.points = mesh_m.points * 1e-3  # meters for GT

models = load_ann_models({'drag_f': '../results/optimization/cubesat_6u_deploy_data_500_sample_20000/drag_f/config_95/seed_0/model.pkl'})

sim_data = {"sigma_N": 0.8, "sigma_T": 0.5, "T_wall": 300.0,
            "alt_km": 450, "time_str": "2015-01-19 00:00:00", "v_inf": 7800.0,
            "spec_srp": 0.2,  # Mostly diffuse reflection (typical for spacecraft)
            "diffuse_srp": 0.6,  # 60% diffuse
            }
T_inf, rho, m_particle, _ = get_atmospheric_condition("2015-01-19 00:00:00", 450)
v_mag = 7640.0
q_inf = 0.5 * rho * v_mag**2

directions = [
    ("x",  [1, 0, 0]),
    ("-x", [-1, 0, 0]),
    ("y",  [0, 1, 0]),
    ("-y", [0, -1, 0]),
    ("z",  [0, 0, 1]),
    ("-z", [0, 0, -1]),
    ("xy", [1, 1, 0]),
]

print(f"{'Dir':>4s}  {'GT F/q':>30s}  {'Nplate F/q':>30s}  {'ANN F/q':>30s}  {'GT/Npl':>8s}  {'ANN/GT':>8s}")

for label, d in directions:
    d = np.array(d, dtype=float)
    d = d / np.linalg.norm(d)
    v_body = d * v_mag

    # GT ray-tracing (mm mesh for consistency with training)
    res_prop = compute_ray_tracing_fast_optimized(mesh, d, 500, 500, verbose=0)
    F_gt, T_gt, F_srp, T_srp = compute_ray_perturbation_step(res_prop, sim_data)
    gt_fq = F_gt / q_inf

    # N-plate (m faces)
    F_np, _ = compute_analytical_nplate_step(v_body, sim_data, meta['nplate_faces_m'])
    np_fq = F_np / q_inf

    # ANN
    ann_fq = ann_predict_force(v_body, models['drag_f'])

    gt_mag = np.linalg.norm(gt_fq)
    np_mag = np.linalg.norm(np_fq)
    ann_mag = np.linalg.norm(ann_fq)

    ratio_gt_np = gt_mag / np_mag if np_mag > 1e-15 else 0
    ratio_ann_gt = ann_mag / gt_mag if gt_mag > 1e-15 else 0

    print(f"{label:>4s}  {str(np.round(gt_fq, 4)):>30s}  {str(np.round(np_fq, 4)):>30s}  {str(np.round(ann_fq, 4)):>30s}  {ratio_gt_np:>8.4f}  {ratio_ann_gt:>8.4f}")
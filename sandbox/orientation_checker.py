"""
Created by Elias Obreque
Date: 09/06/2026
email: els.obrq@gmail.com
"""
import numpy as np
import sys
sys.path.insert(0, '.')
from core.ann_tools import load_ann_models, ann_predict_force
from core.drag_models import compute_analytical_nplate_step, get_dynamic_pressure
from models.satellite_geometries import get_sat

_, meta = get_sat("6u_deploy")
models = load_ann_models({'drag_f': '../results/optimization/cubesat_6u_deploy_data_500_sample_20000/drag_f/config_95/seed_0/model.pkl'})
sim_data = {"sigma_N": 0.8, "sigma_T": 0.5, "T_wall": 300.0,
            "alt_km": 350, "time_str": "2015-01-19 00:00:00"}

directions = [
    [1, 0, 0], [-1, 0, 0],
    [0, 1, 0], [0, -1, 0],
    [0, 0, 1], [0, 0, -1],
    [1, 1, 0], [-1, 1, 0],
    [1, 0, 1], [0, 1, 1],
]

v_mag = 7700.0
print(f"{'Direction':>15s}  {'ANN F/q':>30s}  {'Nplate F/q':>30s}  {'Ratio |ANN|/|Nplate|':>20s}")
for d in directions:
    d = np.array(d, dtype=float)
    d = d / np.linalg.norm(d)
    v_body = d * v_mag

    F_ann = ann_predict_force(v_body, models['drag_f'])
    q = get_dynamic_pressure(v_body, 350, "2015-01-19 00:00:00")
    F_np, _ = compute_analytical_nplate_step(v_body, sim_data, meta['nplate_faces_m'])

    ann_fq = F_ann
    np_fq = F_np / q
    ratio = np.linalg.norm(ann_fq) / np.linalg.norm(np_fq) if np.linalg.norm(np_fq) > 1e-15 else 0

    print(f"{str(d):>15s}  {str(np.round(ann_fq, 4)):>30s}  {str(np.round(np_fq, 4)):>30s}  {ratio:>20.4f}")

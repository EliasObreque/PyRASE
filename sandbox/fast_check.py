import numpy as np
import sys
sys.path.insert(0, '.')
from core.ann_tools import load_ann_models, ann_predict_force
from core.drag_models import get_dynamic_pressure, compute_analytical_nplate_step
from models.satellite_geometries import get_sat

_, meta = get_sat("6u_deploy")

# Load one ANN seed
models = load_ann_models({'drag_f': 'results/optimization/cubesat_6u_deploy_data_500_sample_20000/drag_f/config_95/seed_0/model.pkl'})

# Test direction: flow in -z (head-on to z=300 face)
v_body = np.array([0.0, 0.0, -7500.0])
v_unit = v_body / np.linalg.norm(v_body)

# ANN prediction (non-dimensionalized)
F_ann = ann_predict_force(v_body, models['drag_f'])
print(f"ANN raw output:  {F_ann}")

# N-plate for same conditions
sim_data = {"sigma_N": 0.8, "sigma_T": 0.5, "T_wall": 300.0,
            "alt_km": 250, "time_str": "2015-01-19 00:00:00",
            "spec_srp": 0.2, "diffuse_srp": 0.6}
q = get_dynamic_pressure(v_body, 250, "2015-01-19 00:00:00")
F_np, _ = compute_analytical_nplate_step(v_body, sim_data, meta['nplate_faces'])

print(f"N-plate F/q:     {F_np / q}")
print(f"q_inf:           {q}")
print(f"ANN force:       {q * F_ann * 1e-6}  [N]")
print(f"N-plate force:   {F_np * 1e-6}  [N]")
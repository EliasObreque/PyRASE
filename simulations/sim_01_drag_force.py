#!/usr/bin/env python3
"""
Simulation 01: Drag Force — Orbit Propagation (no J2, no attitude)

All inputs to orbit_propagation are in SI (m, m², N).
GT mesh converted to meters at load time.
N-plate faces and A_ref in SI from satellite_geometries.
ANN outputs already in SI after inverse_transform.
"""
import sys
import os
import argparse
import pickle
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.satellite_geometries import get_sat
from core.orbit_propagation import propagate_orbit, kepler_state, MU_EARTH, R_EARTH
from core.ann_tools import load_ann_models

ALTITUDES_KM = [250, 350, 450]
N_SEEDS = 5
SKIP_NPLATE = False
ONLY_NPLATE = False
DEFAULT_CONFIG = 7
NEW_DATA = "cubesat_6u_deploy_data_500_sample_50000"
OPT_BASE = "results/optimization/" + NEW_DATA
SIM_NAME = "sim_01_drag_force"
RESULT_DIR = "results/simulations/" + NEW_DATA + "/" + SIM_NAME

def build_sim_data(alt_km):
    return {
        "sigma_N": 0.8,
        "sigma_T": 0.5,
        "T_wall": 300.0,
        "spec_srp": 0.2,
        "diffuse_srp": 0.6,
        "alt_km": alt_km,
        "time_str": "2025-10-23T12:00:00",
        "v_inf": np.sqrt(398600.4 / (6371 + alt_km)) * 1000.0,
        "jd": 2460972.0,
    }


def save_result(out_dir, filename, t, y, elapsed):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{filename}.pkl")
    with open(path, 'wb') as f:
        pickle.dump({'t': t, 'states': y, 'elapsed_s': elapsed}, f)
    print(f"  Saved {path} ({elapsed:.1f}s)")


def run_model(params, state0, duration_s, output_dt, out_dir, filename,
              desc, method, rtol, atol):
    t0 = time.time()
    sol = propagate_orbit(state0, (0, duration_s), params,
                          method=method, rtol=rtol, atol=atol,
                          show_progress=True, desc=desc)
    elapsed = time.time() - t0
    t_eval = np.arange(0, duration_s + output_dt, output_dt)
    t_eval = t_eval[t_eval <= sol.t[-1]]
    states = sol.sol(t_eval).T
    save_result(out_dir, filename, t_eval, states, elapsed)


def _run_ann_seed(args):
    (seed_idx, model_path, state0, sim_data, base_params,
     duration_s, output_dt, method, rtol, atol, out_dir) = args
    ann_model = load_ann_models({'drag_f': model_path}, device='cpu')
    params = {**base_params,
              'model_type': 'ann',
              'ann_models': ann_model,
              'device': 'cpu',
              'sim_data': sim_data.copy()}
    t0 = time.time()
    sol = propagate_orbit(state0, (0, duration_s), params,
                          method=method, rtol=rtol, atol=atol,
                          show_progress=False)
    elapsed = time.time() - t0
    t_eval = np.arange(0, duration_s + output_dt, output_dt)
    t_eval = t_eval[t_eval <= sol.t[-1]]
    states = sol.sol(t_eval).T
    save_result(out_dir, f'ann_seed_{seed_idx}', t_eval, states, elapsed)
    return seed_idx, elapsed


def run_altitude(alt_km, duration_s, output_dt, method, rtol, atol, mesh, meta, config_id):
    state0 = kepler_state(alt_km, inc_deg=45.0, raan_deg=30.0)
    sim_data = build_sim_data(alt_km)
    out_dir = os.path.join(RESULT_DIR, f"config_{config_id}", f"{int(alt_km)}km")

    base_params = {
        'mass': meta['mass'],
        'A_ref': meta['A_ref_m2'],
        'include_drag': True,
        'include_srp': False,
        'include_j2': False,
    }

    # 1. Ground Truth (mesh already in meters)
    if not ONLY_NPLATE:
        print(f"\n  [GT] alt={alt_km} km")
        run_model({**base_params, 'model_type': 'ground_truth', 'mesh': mesh,
                   'res_x': 750, 'res_y': 750, 'sim_data': sim_data.copy()},
                  state0, duration_s, output_dt, out_dir, 'ground_truth',
                  f'GT {alt_km}km', method, rtol, atol)

    # 2. N-plate (faces in SI)
    if not SKIP_NPLATE:
        print(f"  [N-plate] alt={alt_km} km")
        run_model({**base_params, 'model_type': 'nplate',
                   'nplate_faces': meta['nplate_faces_m'], 'sim_data': sim_data.copy()},
                  state0, duration_s, output_dt, out_dir, 'nplate',
                  f'Nplate {alt_km}km', method, rtol, atol)

    # 3. Spherical (A_ref in SI)
    if not ONLY_NPLATE:
        print(f"  [Spherical] alt={alt_km} km")
        run_model({**base_params, 'model_type': 'spherical', 'sim_data': sim_data.copy()},
                  state0, duration_s, output_dt, out_dir, 'spherical',
                  f'Sph {alt_km}km', method, rtol, atol)

    # 4. ANN — 5 seeds in parallel
    if not ONLY_NPLATE:
        print(f"  [ANN] alt={alt_km} km, {N_SEEDS} seeds")
        seed_args = []
        for s in range(N_SEEDS):
            model_path = os.path.join(OPT_BASE, "drag_f", f"config_{config_id}",
                                       f"seed_{s}", "model.pkl")
            seed_args.append((s, model_path, state0, sim_data, base_params,
                              duration_s, output_dt, method, rtol, atol, out_dir))
        with Pool(N_SEEDS) as pool:
            results = pool.map(_run_ann_seed, seed_args)
        for seed_idx, elapsed in results:
            print(f"    seed {seed_idx}: {elapsed:.1f}s")


def main():
    global NEW_DATA, OPT_BASE, RESULT_DIR, SKIP_NPLATE, ONLY_NPLATE
    parser = argparse.ArgumentParser(description="Sim 01: Drag Force Orbit Propagation")
    parser.add_argument('--duration', type=float, default=1440,
                        help='Duration in minutes (default: 1440 = 24h)')
    parser.add_argument('--output-dt', type=float, default=1.0,
                        help='Output cadence in seconds (default: 1.0)')
    parser.add_argument('--method', type=str, default='RK45',
                        help='Integration method (default: RK45)')
    parser.add_argument('--rtol', type=float, default=1e-10,
                        help='Relative tolerance (default: 1e-10)')
    parser.add_argument('--atol', type=float, default=1e-12,
                        help='Absolute tolerance (default: 1e-12)')
    parser.add_argument('--altitudes', type=float, nargs='+', default=ALTITUDES_KM,
                        help='Altitudes in km (default: 200 300 400)')
    parser.add_argument('--config', type=int, default=DEFAULT_CONFIG,
                        help=f'ANN config id (default: {DEFAULT_CONFIG})')
    parser.add_argument('--dataset', type=str, default=NEW_DATA,
                        help='Dataset folder name (default: %(default)s)')
    parser.add_argument('--geometry', type=str, default='6u_deploy',
                        help='Geometry key passed to get_sat (default: %(default)s)')
    parser.add_argument('--skip-nplate', action='store_true',
                        help='Run every model except the N-plate baseline')
    parser.add_argument('--only-nplate', action='store_true',
                        help='Run only the N-plate baseline (adds it to existing results)')
    args = parser.parse_args()
    SKIP_NPLATE = args.skip_nplate
    ONLY_NPLATE = args.only_nplate
    if SKIP_NPLATE and ONLY_NPLATE:
        raise SystemExit("--skip-nplate and --only-nplate are mutually exclusive")

    NEW_DATA = args.dataset
    OPT_BASE = "results/optimization/" + NEW_DATA
    RESULT_DIR = "results/simulations/" + NEW_DATA + "/" + SIM_NAME

    duration_s = args.duration * 60.0
    print(f"Sim 01: Drag Force | {args.method} | rtol={args.rtol}")
    print(f"  Duration: {args.duration:.0f} min | Output: {args.output_dt} s")
    print(f"  Altitudes: {args.altitudes}")
    print(f"  ANN config: {args.config}")

    mesh, meta = get_sat(args.geometry)
    # Convert mesh to meters for GT ray-tracing
    mesh.points = mesh.points * 1e-3
    print(f"  Mesh: {mesh.n_cells} cells (converted to m), mass: {meta['mass']} kg")

    for alt_km in args.altitudes:
        print(f"\n{'='*60}")
        print(f"ALTITUDE: {alt_km} km")
        print(f"{'='*60}")
        run_altitude(alt_km, duration_s, args.output_dt, args.method,
                     args.rtol, args.atol, mesh, meta, args.config)

    print(f"\nDone. Results in {RESULT_DIR}/")


if __name__ == '__main__':
    main()
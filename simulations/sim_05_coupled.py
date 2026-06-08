#!/usr/bin/env python3
"""
Simulation 05: Coupled Orbit + Attitude (Drag + SRP + J2 + GG)

Compares: Ground Truth vs N-plate vs Spherical vs ANN (5 seeds)
Altitude: 500 km only
Full coupling: forces affect orbit, torques affect attitude, attitude affects forces.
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
from core.orbit_propagation import (
    coupled_derivatives, propagate_rk4, MU_EARTH, R_EARTH
)
from core.ann_tools import load_ann_models

ALTITUDES_KM = [500]
N_SEEDS = 5
OPT_BASE = "results/optimization/cubesat_6u_deploy_data_500_sample_20000"
RESULT_DIR = "results/simulations/sim_05_coupled"
UNIT_FORCE = 1e-6
UNIT_TORQUE = 1e-9
STATES = ['drag_f', 'drag_t', 'srp_f', 'srp_t']


def coupled_initial_state(alt_km):
    """[r(3), v(3), q(4), omega(3)] = 13 elements."""
    a = R_EARTH + alt_km * 1e3
    v = np.sqrt(MU_EARTH / a)
    r = np.array([a, 0.0, 0.0])
    vel = np.array([0.0, v, 0.0])
    q = np.array([1.0, 0.0, 0.0, 0.0])
    omega = np.array([0.0, 0.0, 0.0])
    return np.concatenate([r, vel, q, omega])


def build_sim_data(alt_km):
    return {
        "sigma_N": 0.8,
        "sigma_T": 0.5,
        "T_wall": 300.0,
        "spec_srp": 0.2,
        "diffuse_srp": 0.6,
        "alt_km": alt_km,
        "time_str": "2015-01-19 00:00:00",
        "v_inf": 7500.0,
        "jd": 2457041.5,
    }


def save_result(out_dir, name, t, y, elapsed):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{name}.pkl")
    with open(path, 'wb') as f:
        pickle.dump({'t': t, 'states': y, 'elapsed_s': elapsed}, f)
    print(f"  Saved {path} ({elapsed:.1f}s)")


def _load_all_ann_models(seed_idx):
    """Load all 4 perturbation models for one seed."""
    paths = {}
    for state in STATES:
        paths[state] = os.path.join(OPT_BASE, state, "config_95",
                                     f"seed_{seed_idx}", "model.pkl")
    return load_ann_models(paths, device='cpu')


def _run_ann_seed(args):
    seed_idx, state0, sim_data, base_params, dt, duration_s, save_every, out_dir = args
    ann_model = _load_all_ann_models(seed_idx)
    params = {**base_params,
              'model_type': 'ann',
              'ann_models': ann_model,
              'device': 'cpu',
              'sim_data': sim_data.copy(),
              'desc': f'ANN s{seed_idx}'}
    t0 = time.time()
    t_a, y_a = propagate_rk4(coupled_derivatives, state0, 0, duration_s,
                              dt, params, save_every, quat_idx=slice(6, 10))
    elapsed = time.time() - t0
    save_result(out_dir, f'ann_seed_{seed_idx}', t_a, y_a, elapsed)
    return seed_idx, elapsed


def run_altitude(alt_km, dt, duration_s, save_every, mesh, meta):
    state0 = coupled_initial_state(alt_km)
    sim_data = build_sim_data(alt_km)
    out_dir = os.path.join(RESULT_DIR, f"{alt_km}km")

    base_params = {
        'mass': meta['mass'],
        'A_ref': meta['A_ref'],
        'I_body': meta['I_body'],
        'include_drag': True,
        'include_srp': True,
        'include_j2': True,
        'include_gg': True,
        'unit_force': UNIT_FORCE,
        'unit_torque': UNIT_TORQUE,
    }

    # 1. Ground Truth
    print(f"\n  [GT] alt={alt_km} km ...")
    params_gt = {**base_params,
                 'model_type': 'ground_truth',
                 'mesh': mesh,
                 'res_x': 500, 'res_y': 500,
                 'sim_data': sim_data.copy(),
                 'desc': f'GT {alt_km}km'}
    t0 = time.time()
    t_gt, y_gt = propagate_rk4(coupled_derivatives, state0, 0, duration_s,
                                dt, params_gt, save_every, quat_idx=slice(6, 10))
    save_result(out_dir, 'ground_truth', t_gt, y_gt, time.time() - t0)

    # 2. N-plate
    print(f"  [N-plate] alt={alt_km} km ...")
    params_np = {**base_params,
                 'model_type': 'nplate',
                 'nplate_faces': meta['nplate_faces'],
                 'sim_data': sim_data.copy(),
                 'desc': f'Nplate {alt_km}km'}
    t0 = time.time()
    t_np, y_np = propagate_rk4(coupled_derivatives, state0, 0, duration_s,
                                dt, params_np, save_every, quat_idx=slice(6, 10))
    save_result(out_dir, 'nplate', t_np, y_np, time.time() - t0)

    # 3. Spherical
    print(f"  [Spherical] alt={alt_km} km ...")
    params_sp = {**base_params,
                 'model_type': 'spherical',
                 'sim_data': sim_data.copy(),
                 'desc': f'Sph {alt_km}km'}
    t0 = time.time()
    t_sp, y_sp = propagate_rk4(coupled_derivatives, state0, 0, duration_s,
                                dt, params_sp, save_every, quat_idx=slice(6, 10))
    save_result(out_dir, 'spherical', t_sp, y_sp, time.time() - t0)

    # 4. ANN — 5 seeds in parallel (load all 4 models per seed)
    print(f"  [ANN] alt={alt_km} km, {N_SEEDS} seeds in parallel ...")
    seed_args = []
    for s in range(N_SEEDS):
        seed_args.append((s, state0, sim_data, base_params,
                          dt, duration_s, save_every, out_dir))

    with Pool(N_SEEDS) as pool:
        results = pool.map(_run_ann_seed, seed_args)

    for seed_idx, elapsed in results:
        print(f"    seed {seed_idx}: {elapsed:.1f}s")


def main():
    parser = argparse.ArgumentParser(description="Sim 05: Coupled Orbit+Attitude")
    parser.add_argument('--duration', type=float, default=1440,
                        help='Duration in minutes (default: 1440 = 24h)')
    parser.add_argument('--dt', type=float, default=0.1,
                        help='RK4 time step in seconds (default: 0.1)')
    parser.add_argument('--save-every', type=int, default=10,
                        help='Save every N steps (default: 10)')
    parser.add_argument('--altitudes', type=float, nargs='+', default=ALTITUDES_KM,
                        help='Altitudes in km (default: 500)')
    args = parser.parse_args()

    duration_s = args.duration * 60.0
    print(f"Sim 05: Coupled Orbit + Attitude (Drag+SRP+J2+GG)")
    print(f"  Duration: {args.duration:.0f} min, dt: {args.dt} s")
    print(f"  Altitudes: {args.altitudes}")

    mesh, meta = get_sat("6u_deploy")
    print(f"  Mesh: {mesh.n_cells} cells, mass: {meta['mass']} kg")
    print(f"  I_diag: {np.diag(meta['I_body'])}")

    for alt_km in args.altitudes:
        print(f"\n{'='*60}")
        print(f"ALTITUDE: {alt_km} km")
        print(f"{'='*60}")
        run_altitude(alt_km, args.dt, duration_s, args.save_every, mesh, meta)

    print(f"\nDone. Results in {RESULT_DIR}/")


if __name__ == '__main__':
    main()
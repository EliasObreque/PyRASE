#!/usr/bin/env python3
"""
Compare ESP32 fixed-step RK4 finals against host RK4 (same integrator).

Runs the host with propagate_rk4 (fixed dt) so the integration scheme matches
the ESP32 exactly. Compares seed-to-seed, per case and altitude.

Cases run separately: drag_f, srp_f (orbit), drag_t, srp_t (attitude).

Requires the ESP32 built with ADVANCE_EPOCH=0 (frozen epoch) for a clean match,
since the host keeps the density epoch frozen (time_str fixed).

Place in the same location as the sim_XX scripts and run:
    python compare_esp32_host.py
"""
import sys
import os

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.satellite_geometries import get_sat
from core.orbit_propagation import (
    orbital_derivatives, attitude_derivatives, propagate_rk4,
    kepler_state, R_EARTH
)
from core.ann_tools import load_ann_models

CONFIG = 7
DATASET = "cubesat_6u_deploy_data_500_sample_50000"
OPT_BASE = "results/optimization/" + DATASET
GEOMETRY = "6u_deploy"
N_SEEDS = 5
DURATION_S = 600.0

CASES = {
    'drag_f': dict(kind='orbit', include_drag=True,  include_srp=False,
                   alts=[250, 350, 450], dt=1.0),
    'srp_f':  dict(kind='orbit', include_drag=False, include_srp=True,
                   alts=[500, 1000, 1500], dt=1.0),
    'drag_t': dict(kind='att',   include_drag=True,  include_srp=False,
                   alts=[250, 350, 450], dt=0.1),
    'srp_t':  dict(kind='att',   include_drag=False, include_srp=True,
                   alts=[500, 1000, 1500], dt=0.1),
}

# ESP32 finals, indexed [case][alt] -> list of per-seed state vectors.
# Fill in the remaining cases/altitudes by pasting the ESP32 output.
# Orbit state: [x, y, z, vx, vy, vz]. Attitude state: [q0, q1, q2, q3, wx, wy, wz].
ESP32 = {
    'drag_f': {
        350: [
            [2.99961410e+06, 5.21337379e+06, 3.01510661e+06, -6.32950911e+03, 1.20697252e+03, 4.21002204e+03],
            [2.99961410e+06, 5.21337378e+06, 3.01510661e+06, -6.32950910e+03, 1.20697251e+03, 4.21002202e+03],
            [2.99961410e+06, 5.21337378e+06, 3.01510661e+06, -6.32950911e+03, 1.20697251e+03, 4.21002203e+03],
            [2.99961410e+06, 5.21337378e+06, 3.01510661e+06, -6.32950911e+03, 1.20697250e+03, 4.21002203e+03],
            [2.99961410e+06, 5.21337379e+06, 3.01510660e+06, -6.32950911e+03, 1.20697251e+03, 4.21002202e+03],
        ],
        450: [
            [3.12820710e+06, 5.27417781e+06, 3.00346832e+06, -6.23110855e+03, 1.28690725e+03, 4.23004837e+03],
            [3.12820710e+06, 5.27417781e+06, 3.00346832e+06, -6.23110854e+03, 1.28690725e+03, 4.23004837e+03],
            [3.12820710e+06, 5.27417781e+06, 3.00346832e+06, -6.23110855e+03, 1.28690725e+03, 4.23004837e+03],
            [3.12820710e+06, 5.27417781e+06, 3.00346832e+06, -6.23110855e+03, 1.28690725e+03, 4.23004837e+03],
            [3.12820710e+06, 5.27417781e+06, 3.00346832e+06, -6.23110855e+03, 1.28690725e+03, 4.23004837e+03],
        ],
    },
    'drag_t': {
        250: [
            [9.44125192e-01, 3.14578545e-02, 6.30503305e-02, 3.21966894e-01, -8.24983782e-03, 4.28857407e-03, -5.97220903e-04],
            [9.44466631e-01, 5.35688732e-02, 5.03738652e-02, 3.20274309e-01, -1.04465085e-02, 3.70855825e-03, -5.93854528e-04],
            [9.45668213e-01, 4.33068223e-02, 4.65209076e-02, 3.18860400e-01, -9.96217796e-03, 3.72862925e-03, -6.38501547e-04],
            [9.48296210e-01, 3.43169441e-02, 2.98596965e-02, 3.14109924e-01, -8.10878413e-03, 3.15624278e-03, -7.26507312e-04],
            [9.44685869e-01, 4.00164772e-02, 8.99175424e-03, 3.25401966e-01, -7.31894721e-03, 3.52634479e-03, -7.32652441e-04],
        ],
        350: [
            [5.40886050e-01, 5.85739983e-01, -1.56811555e-01, 5.82890290e-01, -1.19614124e-02, 5.32639249e-03, 9.61689244e-05],
            [5.13706851e-01, 5.99386025e-01, -1.62483824e-01, 5.91980296e-01, -1.20434647e-02, 5.60660100e-03, 9.12874313e-05],
            [5.43680820e-01, 5.74526973e-01, -1.64565871e-01, 5.89277521e-01, -1.19229419e-02, 5.31794887e-03, 6.40076953e-05],
            [5.34594677e-01, 5.88015934e-01, -1.59900977e-01, 5.85557401e-01, -1.20402517e-02, 5.38160538e-03, 6.44933640e-05],
            [5.49574442e-01, 5.70066601e-01, -1.62504033e-01, 5.88714228e-01, -1.19851624e-02, 5.24837243e-03, 2.76842285e-05],
        ],
    },
    'srp_f': {},
    'srp_t': {},
}

# Comparison tolerances (heuristic, float32-net over the run).
POS_TOL = 10.0     # m
VEL_TOL = 1.0e-2   # m/s
QUAT_TOL_DEG = 0.5
OMEGA_TOL = 1.0e-4  # rad/s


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


def host_final(case, alt_km, seed, meta, mesh):
    cfg = CASES[case]
    sim_data = build_sim_data(alt_km)
    model_path = os.path.join(OPT_BASE, case, f"config_{CONFIG}",
                              f"seed_{seed}", "model.pkl")
    ann = load_ann_models({case: model_path}, device='cpu')

    params = {
        'mass': meta['mass'],
        'A_ref': meta['A_ref_m2'],
        'I_body': meta['I_body'],
        'model_type': 'ann',
        'ann_models': ann,
        'device': 'cpu',
        'include_drag': cfg['include_drag'],
        'include_srp': cfg['include_srp'],
        'include_j2': False,
        'include_gg': False,
        'sim_data': sim_data,
        'desc': f'{case} {alt_km}km s{seed}',
    }

    nsteps = int(round(DURATION_S / cfg['dt']))
    if cfg['kind'] == 'orbit':
        state0 = kepler_state(alt_km, inc_deg=45.0, raan_deg=30.0)
        deriv = orbital_derivatives
        quat_idx = None
    else:
        state0 = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        params['alt_km'] = alt_km
        deriv = attitude_derivatives
        quat_idx = slice(0, 4)

    _, y_out = propagate_rk4(deriv, state0, 0.0, DURATION_S, cfg['dt'],
                             params, save_every=nsteps, quat_idx=quat_idx)
    yf = y_out[-1].copy()
    if cfg['kind'] == 'att':
        yf[:4] /= np.linalg.norm(yf[:4])
    return yf


def quat_angle_deg(qa, qb):
    d = abs(float(np.dot(qa[:4], qb[:4])))
    d = min(1.0, max(0.0, d))
    return np.degrees(2.0 * np.arccos(d))


def report_orbit(case, alt_km, seed, host, esp):
    dr = host[:3] - esp[:3]
    dv = host[3:6] - esp[3:6]
    pos_err = np.linalg.norm(dr)
    vel_err = np.linalg.norm(dv)
    ok = (pos_err < POS_TOL) and (vel_err < VEL_TOL)
    tag = "PASS" if ok else "CHECK"
    print(f"  seed {seed}  |dr|={pos_err:.4e} m  |dv|={vel_err:.4e} m/s  [{tag}]")
    print(f"           dr = {dr[0]:+.3e} {dr[1]:+.3e} {dr[2]:+.3e}")
    print(f"           dv = {dv[0]:+.3e} {dv[1]:+.3e} {dv[2]:+.3e}")
    return ok


def report_att(case, alt_km, seed, host, esp):
    ang = quat_angle_deg(host, esp)
    dw = host[4:7] - esp[4:7]
    w_err = np.linalg.norm(dw)
    ok = (ang < QUAT_TOL_DEG) and (w_err < OMEGA_TOL)
    tag = "PASS" if ok else "CHECK"
    print(f"  seed {seed}  dtheta={ang:.4e} deg  |dw|={w_err:.4e} rad/s  [{tag}]")
    print(f"           dw = {dw[0]:+.3e} {dw[1]:+.3e} {dw[2]:+.3e}")
    return ok


def main():
    mesh, meta = get_sat(GEOMETRY)
    mesh.points = mesh.points * 1e-3

    total = 0
    passed = 0
    for case, cfg in CASES.items():
        for alt_km in cfg['alts']:
            print(f"\n== {case} @ {alt_km} km ==")
            esp_alt = ESP32.get(case, {}).get(alt_km)
            for seed in range(N_SEEDS):
                host = host_final(case, alt_km, seed, meta, mesh)
                if esp_alt is None or seed >= len(esp_alt):
                    with np.printoptions(formatter={'float': '{: .8e}'.format}):
                        print(f"  seed {seed}  host: {host}  (no ESP32 ref)")
                    continue
                esp = np.array(esp_alt[seed], dtype=np.float64)
                total += 1
                if cfg['kind'] == 'orbit':
                    ok = report_orbit(case, alt_km, seed, host, esp)
                else:
                    ok = report_att(case, alt_km, seed, host, esp)
                passed += int(ok)

    if total:
        print(f"\nSummary: {passed}/{total} seed-cases within tolerance.")
    else:
        print("\nNo ESP32 references present; host finals printed only.")


if __name__ == '__main__':
    main()
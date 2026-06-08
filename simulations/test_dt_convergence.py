#!/usr/bin/env python3
"""
dt convergence test: compare dt=0.1, 0.5, 1.0 for N-plate model.
Uses dt=0.1 as reference. Runs one orbit (~90 min) at 350 km.
Tests both orbit (6-state) and attitude (7-state).

Usage:
    python simulations/test_dt_convergence.py
"""
import sys
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.satellite_geometries import get_sat
from core.orbit_propagation import (
    orbital_derivatives, attitude_derivatives, propagate_rk4,
    MU_EARTH, R_EARTH
)

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times"],
    "font.size": 14,
    "axes.labelsize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 11,
    "mathtext.fontset": "stix",
})

ALT_KM = 350
DT_LIST = [0.1, 0.5, 1.0]
COLORS = {0.1: 'black', 0.5: '#1f77b4', 1.0: '#d62728'}
STYLES = {0.1: '-', 0.5: '--', 1.0: ':'}


def build_sim_data():
    return {
        "sigma_N": 0.8,
        "sigma_T": 0.5,
        "T_wall": 300.0,
        "spec_srp": 0.2,
        "diffuse_srp": 0.6,
        "alt_km": ALT_KM,
        "time_str": "2015-01-19 00:00:00",
        "v_inf": 7500.0,
        "jd": 2457041.5,
    }


def run_orbit_convergence(mesh, meta):
    """Run orbit propagation at 3 dt values, return results."""
    a = R_EARTH + ALT_KM * 1e3
    v = np.sqrt(MU_EARTH / a)
    state0 = np.array([a, 0.0, 0.0, 0.0, v, 0.0])
    T_orb = 2 * np.pi * np.sqrt(a**3 / MU_EARTH)
    duration = T_orb * 0.2  # one full orbit

    results = {}
    for dt in DT_LIST:
        sim_data = build_sim_data()
        params = {
            'model_type': 'nplate',
            'mass': meta['mass'],
            'A_ref': meta['A_ref'],
            'nplate_faces': meta['nplate_faces'],
            'include_drag': True,
            'include_srp': False,
            'include_j2': False,
            'unit_force': 1e-6,
            'sim_data': sim_data,
            'desc': f'Orbit dt={dt}',
        }
        # save_every=1 to get full resolution for interpolation
        t, y = propagate_rk4(orbital_derivatives, state0, 0, duration, dt,
                              params, save_every=1)
        results[dt] = {'t': t, 'states': y}
        print(f"  dt={dt}: {len(t)} points, {t[-1]/60:.1f} min")

    return results, duration


def run_attitude_convergence(mesh, meta):
    """Run attitude propagation at 3 dt values."""
    state0 = np.array([1.0, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0])
    duration = 600.0  # 10 minutes (attitude diverges fast)

    results = {}
    for dt in DT_LIST:
        sim_data = build_sim_data()
        params = {
            'model_type': 'nplate',
            'mass': meta['mass'],
            'I_body': meta['I_body'],
            'alt_km': ALT_KM,
            'nplate_faces': meta['nplate_faces'],
            'include_drag': True,
            'include_srp': False,
            'include_gg': False,
            'unit_torque': 1e-9,
            'sim_data': sim_data,
            'desc': f'Att dt={dt}',
        }
        t, y = propagate_rk4(attitude_derivatives, state0, 0, duration, dt,
                              params, save_every=1, quat_idx=slice(0, 4))
        results[dt] = {'t': t, 'states': y}
        print(f"  dt={dt}: {len(t)} points, {t[-1]:.1f} s")

    return results, duration


def interp_to_common(results, dt_ref=0.1):
    """Interpolate all results to the reference time grid."""
    t_ref = results[dt_ref]['t']
    interped = {}
    for dt, data in results.items():
        n_state = data['states'].shape[1]
        states_interp = np.zeros((len(t_ref), n_state))
        for j in range(n_state):
            states_interp[:, j] = np.interp(t_ref, data['t'], data['states'][:, j])
        interped[dt] = states_interp
    return t_ref, interped


def plot_orbit_convergence(results):
    t_ref, interped = interp_to_common(results, dt_ref=0.1)
    r_ref = interped[0.1][:, :3]

    fig, axes = plt.subplots(2, 1, figsize=(8, 7))

    # Panel 1: Altitude vs time
    ax = axes[0]
    for dt in DT_LIST:
        r = interped[dt][:, :3]
        alt = np.linalg.norm(r, axis=1) / 1000 - R_EARTH / 1000
        ax.plot(t_ref / 60, alt, color=COLORS[dt], linestyle=STYLES[dt],
                label=f'dt = {dt} s', linewidth=1.5)
    ax.set_ylabel('Altitude [km]')
    ax.set_title('Orbit Propagation — dt Convergence (N-plate, 350 km)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Panel 2: Position error vs dt=0.1 reference
    ax = axes[1]
    for dt in [0.5, 1.0]:
        r_test = interped[dt][:, :3]
        err = np.linalg.norm(r_test - r_ref, axis=1)
        ax.plot(t_ref / 60, err, color=COLORS[dt], linestyle='-',
                label=f'dt = {dt} s vs dt = 0.1 s', linewidth=1.5)
    ax.set_xlabel('Time [min]')
    ax.set_ylabel('Position Error [m]')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.ticklabel_format(axis='y', style='scientific', scilimits=(0, 0))

    plt.tight_layout()
    plt.show()


def plot_attitude_convergence(results):
    t_ref, interped = interp_to_common(results, dt_ref=0.1)
    q_ref = interped[0.1][:, :4]
    w_ref = interped[0.1][:, 4:]

    fig, axes = plt.subplots(3, 1, figsize=(8, 9))

    # Panel 1: omega_x vs time
    ax = axes[0]
    for dt in DT_LIST:
        w = interped[dt][:, 4:]
        ax.plot(t_ref, w[:, 0], color=COLORS[dt], linestyle=STYLES[dt],
                label=f'dt = {dt} s', linewidth=1.5)
    ax.set_ylabel('$\\omega_x$ [rad/s]')
    ax.set_title('Attitude Propagation — dt Convergence (N-plate, 350 km)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Panel 2: quaternion angle error vs dt=0.1
    ax = axes[1]
    for dt in [0.5, 1.0]:
        q_test = interped[dt][:, :4]
        # Angle between quaternions: theta = 2*arccos(|q_ref . q_test|)
        dot_prod = np.abs(np.sum(q_ref * q_test, axis=1))
        dot_prod = np.clip(dot_prod, 0, 1)
        angle_err = 2 * np.arccos(dot_prod)
        ax.plot(t_ref, np.degrees(angle_err), color=COLORS[dt], linestyle='-',
                label=f'dt = {dt} s vs dt = 0.1 s', linewidth=1.5)
    ax.set_ylabel('Attitude Error [deg]')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Panel 3: omega error magnitude
    ax = axes[2]
    for dt in [0.5, 1.0]:
        w_test = interped[dt][:, 4:]
        w_err = np.linalg.norm(w_test - w_ref, axis=1)
        ax.plot(t_ref, w_err, color=COLORS[dt], linestyle='-',
                label=f'dt = {dt} s vs dt = 0.1 s', linewidth=1.5)
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('$|\\Delta\\omega|$ [rad/s]')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.ticklabel_format(axis='y', style='scientific', scilimits=(0, 0))

    plt.tight_layout()
    plt.show()


def main():
    mesh, meta = get_sat("6u_deploy")

    print("=== Orbit convergence (1 orbit, ~90 min) ===")
    orbit_results, _ = run_orbit_convergence(mesh, meta)
    plot_orbit_convergence(orbit_results)

    print("\n=== Attitude convergence (10 min) ===")
    att_results, _ = run_attitude_convergence(mesh, meta)
    plot_attitude_convergence(att_results)


if __name__ == '__main__':
    main()
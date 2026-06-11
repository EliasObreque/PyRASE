# -*- coding: utf-8 -*-
"""
Orbit Propagation Comparison: Ground Truth vs Spherical vs ANN Models
Created by: O Break
Date: 2025-12-16

Compares three orbit propagation methods:
1. Ground Truth: Full ray tracing with compute_ray_perturbation_step
2. Spherical Model: Classical spherical drag/SRP approximations
3. ANN Model: Neural network trained model (from ESP32 export or pickle)

Features:
- J2 perturbation included in all models
- Selective perturbation comparison (drag only, SRP only, both)
- Comprehensive error analysis and visualization
- Compatible with monitor.py plotting style
"""

import os
import pickle
import time

import numpy as np
import torch
from scipy.integrate import solve_ivp
from tqdm import tqdm
from tqdm import tqdm
import pyvista as pv

from core.compute_perturbation_data import compute_ray_perturbation_step
from core.optimal_ray_tracing import compute_ray_tracing_fast_optimized
from core.drag_models import spherical_drag_force, get_dynamic_pressure, compute_analytical_prism_step, \
    compute_analytical_nplate_step
from core.srp_models import spherical_srp_force, compute_analytical_nplate_srp_step
from core.ann_tools import (load_ann_models, load_ann_model,
                            ann_predict_force, ann_predict_torque, ann_predict)
from core.monitor import plot_orbit_comparison, plot_error_statistics, compute_position_error, compute_velocity_error, \
    plot_orbit_hill_frame_alt

# ==========================
# CONSTANTS
# ==========================

# Earth parameters
MU_EARTH = 3.986004418e14  # m^3/s^2
R_EARTH = 6378137.0  # m
J2 = 1.08262668e-3  # J2 coefficient


# ==========================
# ORBIT DYNAMICS
# ==========================

def j2_acceleration(r_eci):
    """
    Compute J2 perturbation acceleration

    Parameters:
    -----------
    r_eci : np.ndarray (3,)
        Position in ECI frame [m]

    Returns:
    --------
    a_j2 : np.ndarray (3,)
        J2 acceleration [m/s^2]
    """
    r_mag = np.linalg.norm(r_eci)
    x, y, z = r_eci

    factor = -1.5 * J2 * MU_EARTH * R_EARTH ** 2 / r_mag ** 5

    a_j2 = np.array([
        factor * x * (1 - 5 * z ** 2 / r_mag ** 2),
        factor * y * (1 - 5 * z ** 2 / r_mag ** 2),
        factor * z * (3 - 5 * z ** 2 / r_mag ** 2)
    ])

    return a_j2


def sun_position_eci(jd):
    """
    Compute the Sun position vector in ECI (Earth-Centered Inertial) frame.

    Based on the Astronomical Almanac low-precision solar coordinates.

    Parameters
    ----------
    jd : float
        Julian Date

    Returns
    -------
    r_sun : np.ndarray
        Sun position vector in ECI [km], shape (3,)
    """
    # Julian centuries from J2000.0
    T = (jd - 2451545.0) / 36525.0

    # Mean longitude of the Sun [deg]
    L0 = 280.46646 + 36000.76983 * T + 0.0003032 * T ** 2
    L0 = L0 % 360.0

    # Mean anomaly of the Sun [deg]
    M = 357.52911 + 35999.05029 * T - 0.0001537 * T ** 2
    M_rad = np.radians(M % 360.0)

    # Equation of center [deg]
    C = (1.914602 - 0.004817 * T - 0.000014 * T ** 2) * np.sin(M_rad) \
        + (0.019993 - 0.000101 * T) * np.sin(2 * M_rad) \
        + 0.000289 * np.sin(3 * M_rad)

    # Sun's true longitude and true anomaly [deg]
    sun_lon = np.radians((L0 + C) % 360.0)
    nu = M + C

    # Sun-Earth distance [AU]
    e = 0.016708634 - 0.000042037 * T - 0.0000001267 * T ** 2
    r_au = 1.000001018 * (1 - e ** 2) / (1 + e * np.cos(np.radians(nu)))

    # Obliquity of the ecliptic [deg]
    epsilon = np.radians(23.439291 - 0.0130042 * T)

    # Convert to ECI (equatorial) coordinates
    r_km = r_au * 149597870.7  # AU to km

    r_sun = r_km * np.array([
        np.cos(sun_lon),
        np.cos(epsilon) * np.sin(sun_lon),
        np.sin(epsilon) * np.sin(sun_lon)
    ])

    return r_sun


def orbital_derivatives(t, state, params):
    """
    Compute orbital state derivatives with perturbations

    Parameters:
    -----------
    t : float
        Time [s]
    state : np.ndarray (6,)
        [x, y, z, vx, vy, vz] in ECI frame
    params : dict
        {
            'model_type': 'ground_truth', 'spherical', or 'ann'
            'mesh': pv.PolyData (for ground_truth)
            'sim_data': dict
            'A_ref': float
            'mass': float
            'ann_model': torch.nn.Module (for ann)
            'ann_scaler': scaler (for ann)
            'include_drag': bool
            'include_srp': bool
            'res_x': int (for ground_truth)
            'res_y': int (for ground_truth)
        }

    Returns:
    --------
    dstate : np.ndarray (6,)
        State derivatives
    """
    r_eci = state[:3]
    v_eci = state[3:]

    r_mag = np.linalg.norm(r_eci)

    # Two-body acceleration
    a_2body = -MU_EARTH * r_eci / r_mag ** 3

    # J2 perturbation
    a_j2 = j2_acceleration(r_eci) if params.get('include_j2', False) else np.zeros(3)

    # Perturbation acceleration
    a_pert = np.zeros(3)

    model_type = params['model_type']

    sim_data = params['sim_data']
    sim_data['alt_km'] = (r_mag - R_EARTH) / 1000
    sim_data['v_inf'] = np.linalg.norm(v_eci)

    jd_0 = sim_data.get('jd', 2460000.5)
    jd_ = jd_0 + t / 86400.0  # advance JD with elapsed time
    sun_dir = sun_position_eci(jd_)
    sun_dir /= np.linalg.norm(sun_dir)

    if sim_data['alt_km'] < 150:
        dstate = np.zeros(6)
        return dstate
    if model_type == 'ground_truth':
        # Ray tracing model
        mesh = params['mesh']
        res_x = params.get('res_x', 50)
        res_y = params.get('res_y', 50)
        mass = params['mass']

        if params['include_drag']:
            # Velocity in body frame (assume body = ECI for now, can add rotation if needed)
            v_body = -v_eci
            v_mag = np.linalg.norm(v_body)
            if v_mag > 1e-6:
                r_inout = v_body / v_mag

                # Compute ray tracing
                res_prop = compute_ray_tracing_fast_optimized(mesh, r_inout, res_x, res_y, verbose=0)

                # Compute forces
                F_drag_total, T_drag_total, F_srp_total, T_srp_total = compute_ray_perturbation_step(
                    res_prop, sim_data
                )

                a_pert += F_drag_total / mass
        if params['include_srp']:
            r_inout = sun_dir

            # Compute ray tracing
            res_prop = compute_ray_tracing_fast_optimized(mesh, r_inout, res_x, res_y, verbose=0)

            # Compute forces
            F_drag_total, T_drag_total, F_srp_total, T_srp_total = compute_ray_perturbation_step(
                res_prop, sim_data)
            a_pert += F_srp_total / mass
    elif model_type == 'ground_truth_theory':
        v_body = -v_eci
        mass = params['mass']
        if params['include_drag']:
            F_drag_total = compute_analytical_prism_step(v_body, sim_data, params)
            a_pert += F_drag_total / mass
        if params['include_srp']:
            F_srp_total = np.zeros(3)
            a_pert += F_srp_total / mass
    elif model_type == 'nplate':
        v_body = -v_eci
        mass = params['mass']
        faces = params['nplate_faces']
        if params['include_drag']:
            F_drag, _ = compute_analytical_nplate_step(v_body, sim_data, faces)
            a_pert += F_drag / mass
        if params['include_srp']:
            F_srp, _ = compute_analytical_nplate_srp_step(sun_dir, sim_data, faces)
            a_pert += F_srp / mass
    elif model_type == 'spherical':
        # Spherical approximation
        A_ref = params['A_ref']
        mass = params['mass']

        if params['include_drag']:
            F_drag = spherical_drag_force(v_eci, sim_data, A_ref, mass)
            a_pert += F_drag / mass

        if params['include_srp']:
            # Sun direction (simplified: assume constant)
            F_srp = spherical_srp_force(sun_dir, sim_data, A_ref)
            a_pert += F_srp / mass

    elif model_type == 'ann':
        # ANN model with separate force/torque models
        ann_models = params['ann_models']
        mass = params['mass']
        device = params.get('device', 'cpu')

        v_body = -v_eci  # Body frame = ECI frame (simplified)

        # Predict drag force and torque
        if params['include_drag']:
            q_ = get_dynamic_pressure(v_body, sim_data['alt_km'], sim_data['time_str'])

            scale_matrix = sim_data.get("scale_shape", np.eye(3))
            F_drag = q_ * scale_matrix @ ann_predict_force(v_body, ann_models.get('drag_f'), device)
            T_drag = q_ * scale_matrix @ ann_predict_torque(v_body, ann_models.get('drag_t'), device)

            a_pert += F_drag / mass
            # Note: Torque doesn't affect translational motion directly

        # Predict SRP force and torque
        if params['include_srp']:
            # For SRP, we need sun direction (simplified here)
            P_SRP = 4.56e-6  # N/m^2
            F_srp = P_SRP * ann_predict_force(sun_dir, ann_models.get('srp_f'), device)
            T_srp = P_SRP * ann_predict_torque(sun_dir, ann_models.get('srp_t'), device)

            a_pert += F_srp / mass
            # Note: Torque doesn't affect translational motion directly
    elif model_type == "nominal_j2":
        a_pert = np.zeros(3)

    # Total acceleration
    a_total = a_2body + a_j2 + a_pert

    # State derivatives
    dstate = np.concatenate([v_eci, a_total])

    return dstate


# ==========================
# ORBIT PROPAGATION
# ==========================

def propagate_orbit(state0, t_span, params, method='RK45', rtol=1e-9, atol=1e-12,
                    show_progress=True, desc="Propagating orbit", deriv_fn=None):
    """
    Propagate orbit/attitude with specified perturbations using adaptive solve_ivp.

    Parameters:
    -----------
    state0 : np.ndarray
        Initial state vector [m, m/s] or [q, omega]
    t_span : tuple
        (t0, tf) in seconds
    params : dict
        Propagation parameters
    method : str
        Integration method (RK45, DOP853, etc.)
    rtol : float
        Relative tolerance
    atol : float
        Absolute tolerance
    show_progress : bool
        If True, display tqdm progress bar
    desc : str
        Description for progress bar
    deriv_fn : callable or None
        Derivatives function f(t, state, params). Defaults to orbital_derivatives.

    Returns:
    --------
    solution : OdeResult
        Integration result
    """
    if deriv_fn is None:
        deriv_fn = orbital_derivatives

    if show_progress:
        pbar = tqdm(total=100, desc=desc, unit='%', ncols=100,
                    bar_format='{l_bar}{bar}| {n:.1f}/{total:.0f}% [{elapsed}<{remaining}]')

        last_update = {'t': t_span[0], 'pbar_value': 0}

        def derivatives_with_progress(t, state):
            progress = (t - t_span[0]) / (t_span[1] - t_span[0]) * 100
            if progress - last_update['pbar_value'] >= 0.5:
                pbar.n = progress
                pbar.refresh()
                last_update['pbar_value'] = progress
            return deriv_fn(t, state, params)

        try:
            sol = solve_ivp(
                derivatives_with_progress,
                t_span,
                state0,
                method=method,
                rtol=rtol,
                atol=atol,
                dense_output=True
            )
            pbar.n = 100
            pbar.refresh()
        finally:
            pbar.close()
    else:
        sol = solve_ivp(
            deriv_fn,
            t_span,
            state0,
            args=(params,),
            method=method,
            rtol=rtol,
            atol=atol,
            dense_output=True
        )

    return sol


def print_error_summary(results_dict, t_eval):
    """Print error summary for all altitudes"""
    altitudes = sorted([k for k in results_dict.keys() if k != 't_eval'])

    for alt in altitudes:
        print(f"\n{'=' * 70}\nALTITUDE: {alt} km\n{'=' * 70}")

        alt_results = results_dict[alt]
        alt_t_eval = alt_results.get('t_eval', t_eval)

        if 'ground_truth' not in alt_results:
            continue

        r_true = alt_results['ground_truth'].sol(alt_t_eval)[:3, :].T
        v_true = alt_results['ground_truth'].sol(alt_t_eval)[3:, :].T

        for model_name in ['spherical', 'ann']:
            if model_name not in alt_results:
                continue

            r_test = alt_results[model_name].sol(alt_t_eval)[:3, :].T
            v_test = alt_results[model_name].sol(alt_t_eval)[3:, :].T

            pos_error = compute_position_error(r_true, r_test)
            vel_error = compute_velocity_error(v_true, v_test)

            print(f"\n{model_name.upper()}:")
            print(f"  Position Error (final): {pos_error[-1] / 1000:.4f} km")
            print(f"  Position Error (mean):  {np.mean(pos_error) / 1000:.4f} km")
            print(f"  Position Error (max):   {np.max(pos_error) / 1000:.4f} km")
            print(f"  Velocity Error (final): {vel_error[-1]:.6f} m/s")
            print(f"  Velocity Error (mean):  {np.mean(vel_error):.6f} m/s")
            print(f"  Velocity Error (max):   {np.max(vel_error):.6f} m/s")

    print("\n" + "=" * 70)


# ==========================
# FIXED-STEP RK4 INTEGRATOR
# ==========================

def propagate_rk4(deriv_fn, state0, t0, tf, dt, params, save_every=10, quat_idx=None):
    """Fixed-step RK4 integrator.

    Parameters:
    -----------
    deriv_fn : callable(t, state, params) -> dstate
    state0 : np.ndarray
    t0, tf : float (seconds)
    dt : float (seconds)
    params : dict
    save_every : int
        Save state every N steps (output cadence = dt * save_every)
    quat_idx : slice or None
        If provided, renormalize y[quat_idx] after each step to prevent
        quaternion norm drift. E.g. slice(0,4) for attitude, slice(6,10) for coupled.

    Returns:
    --------
    t_out : np.ndarray (N_save,)
    y_out : np.ndarray (N_save, n_state)
    """
    n_steps = int(round((tf - t0) / dt))
    n_save = n_steps // save_every + 1
    n_state = len(state0)

    t_out = np.zeros(n_save)
    y_out = np.zeros((n_save, n_state))

    t = t0
    y = np.array(state0, dtype=np.float64)
    t_out[0] = t
    y_out[0] = y
    idx = 1

    for i in tqdm(range(n_steps), desc=params.get('desc', 'RK4'), miniters=n_steps // 100):
        k1 = dt * deriv_fn(t, y, params)
        k2 = dt * deriv_fn(t + 0.5 * dt, y + 0.5 * k1, params)
        k3 = dt * deriv_fn(t + 0.5 * dt, y + 0.5 * k2, params)
        k4 = dt * deriv_fn(t + dt, y + k3, params)
        y = y + (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
        t = t0 + (i + 1) * dt

        # Renormalize quaternion to prevent unit-norm drift
        if quat_idx is not None:
            y[quat_idx] /= np.linalg.norm(y[quat_idx])

        if (i + 1) % save_every == 0 and idx < n_save:
            t_out[idx] = t
            y_out[idx] = y
            idx += 1

    return t_out[:idx], y_out[:idx]


# ==========================
# QUATERNION UTILITIES
# ==========================

def quat_multiply(q, r):
    """Hamilton product q*r. Convention: q = [w, x, y, z]."""
    w1, x1, y1, z1 = q
    w2, x2, y2, z2 = r
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    ])


def quat_to_dcm(q):
    """Quaternion [w,x,y,z] to DCM (body-from-inertial rotation matrix)."""
    q = q / np.linalg.norm(q)
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)],
        [2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)],
        [2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)]
    ])


def quat_derivative(q, omega):
    """dq/dt = 0.5 * q (*) [0, omega]."""
    return 0.5 * quat_multiply(q, np.array([0.0, omega[0], omega[1], omega[2]]))


def gravity_gradient_torque(r_body, I_body, r_mag):
    """Gravity gradient torque in body frame.
    r_body: unit position vector in body frame
    I_body: inertia tensor (3x3)
    r_mag: distance from Earth center [m]
    """
    return (3.0 * MU_EARTH / r_mag ** 3) * np.cross(r_body, I_body @ r_body)


# ==========================
# ATTITUDE-ONLY DYNAMICS
# ==========================

def attitude_derivatives(t, state, params):
    """Attitude-only propagation on a fixed circular orbit.

    State: [q0, q1, q2, q3, wx, wy, wz] (7,)
    The orbit is prescribed (circular, equatorial). Only attitude evolves.
    """
    q = state[:4]
    omega = state[4:]
    q = q / np.linalg.norm(q)

    I_body = params['I_body']
    model_type = params['model_type']
    sim_data = params['sim_data']

    # Prescribed circular orbit
    alt_m = params['alt_km'] * 1000.0
    a = R_EARTH + alt_m
    n_orb = np.sqrt(MU_EARTH / a ** 3)
    v_circ = np.sqrt(MU_EARTH / a)
    theta = n_orb * t

    v_eci = v_circ * np.array([-np.sin(theta), np.cos(theta), 0.0])
    r_eci = a * np.array([np.cos(theta), np.sin(theta), 0.0])

    C_bi = quat_to_dcm(q)
    T_total = np.zeros(3)

    sim_data['alt_km'] = params['alt_km']
    sim_data['v_inf'] = v_circ

    jd_0 = sim_data.get('jd', 2460000.5)
    jd_ = jd_0 + t / 86400.0  # advance JD with elapsed time
    sun_dir_eci = sun_position_eci(jd_)
    sun_dir_eci = sun_dir_eci / np.linalg.norm(sun_dir_eci)

    if params.get('include_drag', False):
        v_body = C_bi @ (-v_eci)
        if model_type == 'ground_truth':
            mesh = params['mesh']
            res_x = params.get('res_x', 500)
            res_y = params.get('res_y', 500)
            v_mag = np.linalg.norm(v_body)
            if v_mag > 1e-6:
                r_inout = v_body / v_mag
                res_prop = compute_ray_tracing_fast_optimized(mesh, r_inout, res_x, res_y, verbose=0)
                _, T_drag, _, _ = compute_ray_perturbation_step(res_prop, sim_data)
                T_total += T_drag
        elif model_type == 'nplate':
            _, T_drag = compute_analytical_nplate_step(v_body, sim_data, params['nplate_faces'])
            T_total += T_drag
        elif model_type == 'ann':
            ann_models = params['ann_models']
            device = params.get('device', 'cpu')
            q_dyn = get_dynamic_pressure(v_body, sim_data['alt_km'], sim_data['time_str'])
            T_drag = q_dyn * ann_predict_torque(v_body, ann_models.get('drag_t'), device)
            T_total += T_drag

    if params.get('include_srp', False):
        sun_body = C_bi @ sun_dir_eci
        if model_type == 'ground_truth':
            mesh = params['mesh']
            res_x = params.get('res_x', 500)
            res_y = params.get('res_y', 500)
            res_prop = compute_ray_tracing_fast_optimized(mesh, sun_body, res_x, res_y, verbose=0)
            _, _, _, T_srp = compute_ray_perturbation_step(res_prop, sim_data)
            T_total += T_srp
        elif model_type == 'nplate':
            _, T_srp = compute_analytical_nplate_srp_step(sun_body, sim_data, params['nplate_faces'])
            T_total += T_srp
        elif model_type == 'ann':
            ann_models = params['ann_models']
            device = params.get('device', 'cpu')
            P_SRP = 4.56e-6
            T_srp = P_SRP * ann_predict_torque(sun_body, ann_models.get('srp_t'), device)
            T_total += T_srp

    if params.get('include_gg', False):
        r_body = C_bi @ (r_eci / np.linalg.norm(r_eci))
        T_total += gravity_gradient_torque(r_body, I_body, np.linalg.norm(r_eci))

    # Euler equation: I * dw/dt = T - w x (I*w)
    I_omega = I_body @ omega
    domega = np.linalg.solve(I_body, T_total - np.cross(omega, I_omega))
    dq = quat_derivative(q, omega)

    return np.concatenate([dq, domega])


# ==========================
# COUPLED ORBIT + ATTITUDE
# ==========================

def coupled_derivatives(t, state, params):
    """Full coupled translational + rotational dynamics.

    State: [r(3), v(3), q(4), omega(3)] (13,)
    """
    r_eci = state[:3]
    v_eci = state[3:6]
    q = state[6:10]
    omega = state[10:]
    q = q / np.linalg.norm(q)

    r_mag = np.linalg.norm(r_eci)
    I_body = params['I_body']
    mass = params['mass']
    model_type = params['model_type']
    sim_data = params['sim_data']

    # Two-body + J2
    a_2body = -MU_EARTH * r_eci / r_mag ** 3
    a_j2 = j2_acceleration(r_eci) if params.get('include_j2', False) else np.zeros(3)

    C_bi = quat_to_dcm(q)

    sim_data['alt_km'] = (r_mag - R_EARTH) / 1000.0
    sim_data['v_inf'] = np.linalg.norm(v_eci)

    jd_0 = sim_data.get('jd', 2460000.5)
    jd_ = jd_0 + t / 86400.0  # advance JD with elapsed time
    sun_dir_eci = sun_position_eci(jd_)
    sun_dir_eci = sun_dir_eci / np.linalg.norm(sun_dir_eci)

    F_body = np.zeros(3)
    T_body = np.zeros(3)

    if sim_data['alt_km'] < 150:
        return np.zeros(13)

    if params.get('include_drag', False):
        v_body = C_bi @ (-v_eci)
        v_mag = np.linalg.norm(v_body)
        if v_mag > 1e-6:
            if model_type == 'ground_truth':
                mesh = params['mesh']
                r_inout = v_body / v_mag
                res_prop = compute_ray_tracing_fast_optimized(
                    mesh, r_inout, params.get('res_x', 500), params.get('res_y', 500), verbose=0)
                F_d, T_d, _, _ = compute_ray_perturbation_step(res_prop, sim_data)
                F_body += F_d
                T_body += T_d
            elif model_type == 'nplate':
                F_d, T_d = compute_analytical_nplate_step(v_body, sim_data, params['nplate_faces'])
                F_body += F_d
                T_body += T_d
            elif model_type == 'spherical':
                F_drag = spherical_drag_force(v_eci, sim_data, params['A_ref'], mass)
                F_body += C_bi @ F_drag
            elif model_type == 'ann':
                ann_models = params['ann_models']
                device = params.get('device', 'cpu')
                q_dyn = get_dynamic_pressure(v_body, sim_data['alt_km'], sim_data['time_str'])
                F_body += q_dyn * ann_predict_force(v_body, ann_models.get('drag_f'), device)
                T_body += q_dyn * ann_predict_torque(v_body, ann_models.get('drag_t'), device)

    if params.get('include_srp', False):
        sun_body = C_bi @ sun_dir_eci
        if model_type == 'ground_truth':
            mesh = params['mesh']
            res_prop = compute_ray_tracing_fast_optimized(
                mesh, sun_body, params.get('res_x', 500), params.get('res_y', 500), verbose=0)
            _, _, F_s, T_s = compute_ray_perturbation_step(res_prop, sim_data)
            F_body += F_s
            T_body += T_s
        elif model_type == 'nplate':
            F_s, T_s = compute_analytical_nplate_srp_step(sun_body, sim_data, params['nplate_faces'])
            F_body += F_s
            T_body += T_s
        elif model_type == 'spherical':
            F_srp = spherical_srp_force(sun_dir_eci, sim_data, params['A_ref'])
            F_body += C_bi @ F_srp
        elif model_type == 'ann':
            ann_models = params['ann_models']
            device = params.get('device', 'cpu')
            P_SRP = 4.56e-6
            F_body += P_SRP * ann_predict_force(sun_body, ann_models.get('srp_f'), device)
            T_body += P_SRP * ann_predict_torque(sun_body, ann_models.get('srp_t'), device)

    if params.get('include_gg', False):
        r_body = C_bi @ (r_eci / r_mag)
        T_body += gravity_gradient_torque(r_body, I_body, r_mag)

    # Translational: force body -> ECI
    a_pert = (C_bi.T @ F_body) / mass
    a_total = a_2body + a_j2 + a_pert

    # Rotational: Euler equation
    I_omega = I_body @ omega
    domega = np.linalg.solve(I_body, T_body - np.cross(omega, I_omega))
    dq = quat_derivative(q, omega)

    return np.concatenate([v_eci, a_total, dq, domega])


def kepler_state(alt_km, inc_deg=45.0, raan_deg=0.0, argp_deg=0.0, nu_deg=0.0, ecc=0.0):
    """
    Classical orbital elements to ECI state vector.

    Parameters:
        alt_km   : altitude [km] (defines semi-major axis for circular/near-circular)
        inc_deg  : inclination [deg]
        raan_deg : right ascension of ascending node [deg]
        argp_deg : argument of perigee [deg]
        nu_deg   : true anomaly [deg]
        ecc      : eccentricity (0 = circular)

    Returns:
        state : np.ndarray (6,) — [x, y, z, vx, vy, vz] in ECI [m, m/s]
    """
    a = R_EARTH + alt_km * 1e3
    i = np.radians(inc_deg)
    Omega = np.radians(raan_deg)
    omega = np.radians(argp_deg)
    nu = np.radians(nu_deg)

    p = a * (1 - ecc ** 2)
    r_mag = p / (1 + ecc * np.cos(nu))

    # Position and velocity in perifocal frame (PQW)
    r_pqw = r_mag * np.array([np.cos(nu), np.sin(nu), 0.0])
    v_pqw = np.sqrt(MU_EARTH / p) * np.array([-np.sin(nu), ecc + np.cos(nu), 0.0])

    # Rotation matrix: PQW → ECI
    cO, sO = np.cos(Omega), np.sin(Omega)
    cw, sw = np.cos(omega), np.sin(omega)
    ci, si = np.cos(i), np.sin(i)

    R = np.array([
        [cO * cw - sO * sw * ci, -cO * sw - sO * cw * ci, sO * si],
        [sO * cw + cO * sw * ci, -sO * sw + cO * cw * ci, -cO * si],
        [sw * si, cw * si, ci]
    ])

    r_eci = R @ r_pqw
    v_eci = R @ v_pqw
    return np.concatenate([r_eci, v_eci])

if __name__ == "__main__":
    pass
"""
Created by Elias Obreque
Date: 07/10/2025
email: els.obrq@gmail.com
"""

import os
os.environ['ENABLE_IERS_LOAD'] = 'false'
from astropy.utils import iers
iers.conf.auto_download = False          # no salir a la red
iers.conf.auto_max_age = None            # no considerar los datos "viejos"

import numpy as np
from scipy.special import erf
from pyatmos import read_sw_nrlmsise00, nrlmsise00, jb2008

FILE_PATH = os.path.dirname(os.path.realpath(__file__))
sw_file = os.path.join(FILE_PATH, 'sw_data', 'SW-All.csv')
swdata = read_sw_nrlmsise00(sw_file)

# Try to load native C DLL density model (faster per-call)
_USE_DLL_DENSITY = False
try:
    from core.density_model import compute_density_single, get_sw_at_mjd
    # Test that the DLL actually loads (fails on Linux / missing DLL)
    compute_density_single(57041.0, 0.0, 0.0, 350.0, 150.0, 150.0, 4.0)
    _USE_DLL_DENSITY = True
    print("[drag_models] Using native C DLL density model")
except Exception as error:
    _USE_DLL_DENSITY = False
    print("[drag_models] DLL density not available, using pyatmos: ", error)

# Cache for time_str -> MJD conversion (avoids re-parsing millions of times)
_mjd_cache = {}

def _time_str_to_mjd(time_str):
    if time_str in _mjd_cache:
        return _mjd_cache[time_str]
    from datetime import datetime
    dt = datetime.strptime(time_str, "%Y-%m-%d %H:%M:%S")
    jd = (367 * dt.year
          - int(7 * (dt.year + int((dt.month + 9) / 12)) / 4)
          + int(275 * dt.month / 9)
          + dt.day + 1721013.5
          + (dt.hour + dt.minute / 60 + dt.second / 3600) / 24)
    mjd = jd - 2400000.5
    _mjd_cache[time_str] = mjd
    return mjd



# === Physical parameters (SI) ===
kB = 1.3806488e-23 # J/K
NA = 6.02214076e23  # 1/mol            # kg/mol
# Gas properties (atomic oxygen dominant at 200 km)

# Molecular masses (g/mol)
M_species = {
    'He': 4.0026,
    'O': 15.999,      # Atomic oxygen
    'N2': 28.0134,
    'O2': 31.9988,
    'Ar': 39.948,
    'H': 1.00794,
    'N': 14.0067,     # Atomic nitrogen
}


def get_atmospheric_condition(t: str, alt, lat=0.0, lon=0.0):
    if _USE_DLL_DENSITY:
        mjd = _time_str_to_mjd(t)
        f107, f107a, ap = get_sw_at_mjd(mjd)
        rho = compute_density_single(mjd, lat, lon, alt, f107, f107a, ap)
    else:
        output = nrlmsise00(t, (lat, lon, alt), swdata)
        rho = output.rho

    # 100% atomic O (not O2) — consistent with training data
    m_mean = M_species["O"]
    # Convert to kg/mol for gas constant calculation
    m_mean_kg = m_mean / 1000
    # Calculate specific gas constant for this altitude
    r_specific = 8314.46 / m_mean  # J/(kg·K)

    m_particle = m_mean_kg / NA  # kg

    # grace
    T = 1000  # GRACE

    return T, rho, m_particle, r_specific


def get_tangential_vector(ray_dir, normal_cell):
    # Build tangent unit vector (orthonormal basis {n, t_hat}) consistent with ray_dir
    ref = np.cross(ray_dir, normal_cell)  # (N,3)
    ref_norm = np.linalg.norm(ref, axis=1, keepdims=True)
    ref_norm[ref_norm == 0.0] = 1.0
    ref = ref / ref_norm
    t_hat = np.cross(normal_cell, ref)
    t_norm = np.linalg.norm(t_hat, axis=1, keepdims=True)
    t_norm[t_norm == 0.0] = 1.0
    t_hat = t_hat / t_norm
    return t_hat

def compute_fmf_drag_model(q_vel, ray_dir, normal_cell, hits_pos, area_proj, cn, ct,
                           com_m=np.zeros(3)):

    t_hat = get_tangential_vector(ray_dir, normal_cell)

    # Drag force per hit on the surface patch:
    # F_d = q * A_surf * ( cn * n + ct * t_hat )
    # Equation 11.24

    r_m = hits_pos - com_m
    f_d = q_vel * area_proj[:, None] * (cn[:, None] * (-normal_cell) + ct[:, None] * t_hat)  # (N,3)
    t_d = np.cross(r_m, f_d)  # (N,3)

    # === Sums ===
    f_drag_total = f_d.sum(axis=0)
    t_drag_total = t_d.sum(axis=0)
    return f_drag_total, t_drag_total, f_d, t_d

def compute_coefficients_schaaf(cos_th, v_mag, sigma_d, sigma_t, temp_inf, temp_wall, m_particle):
    # Schaaf and Chambre
    cos_th = np.abs(cos_th)
    vm = np.sqrt(2.0 * kB * temp_inf / m_particle)
    s_ = v_mag / vm  # speed ratio (scalar)
    # === Free-molecular drag model (vectorized) ===
    s_n = s_ * cos_th
    s_t = s_ * np.sqrt(np.maximum(0.0, 1.0 - cos_th ** 2))
    Pi = s_n * np.exp(-(s_n ** 2)) + np.sqrt(np.pi) * (s_n ** 2 + 0.5) * (1.0 + erf(s_n))
    Chi = np.exp(-(s_n ** 2)) + np.sqrt(np.pi) * s_n * (1.0 + erf(s_n))

    term1 = ((2.0 - sigma_d) / np.sqrt(np.pi)) * Pi / (s_ ** 2)
    term2 = (sigma_d / 2.0) * Chi / (s_ ** 2) * np.sqrt(temp_wall / temp_inf)
    cn = term1 + term2  # normal coefficient per hit (N)
    ct = sigma_t * s_t * Chi / (np.sqrt(np.pi) * s_ ** 2)
    return cn, ct

def compute_sphere_drag_model(q_vel, v_vec, a_proj_2d_sphere):
    return q_vel * v_vec * a_proj_2d_sphere


def spherical_drag_force(velocity_body, sim_data, A_ref, mass):
    """
    Compute drag force using spherical model

    Parameters:
    -----------
    velocity_body : np.ndarray (3,)
        Velocity in body frame [m/s]
    sim_data : dict
        Simulation parameters
    A_ref : float
        Reference area [m^2]
    mass : float
        Spacecraft mass [kg]

    Returns:
    --------
    F_drag : np.ndarray (3,)
        Drag force [N]
    """
    v_mag = np.linalg.norm(velocity_body)
    if v_mag < 1e-6:
        return np.zeros(3)

    v_unit = velocity_body / v_mag

    # Get atmospheric properties
    alt_km = sim_data['alt_km']
    time_str = sim_data['time_str']
    T_inf, rho, m_particle, r_specific = get_atmospheric_condition(time_str, alt_km)

    # Dynamic pressure
    q_inf = 0.5 * rho * v_mag ** 2

    # Speed ratio
    vm = np.sqrt(2.0 * 1.3806488e-23 * T_inf / m_particle)
    s = v_mag / vm

    # Drag coefficient from CLL model
    sigma_N = sim_data['sigma_N']
    sigma_T = sim_data['sigma_T']
    T_wall = sim_data['T_wall']
    T_ratio = T_wall / T_inf

    Cd = get_sphere_drag_coefficient(s, T_ratio, sigma_N, sigma_T)

    # Drag force (opposite to velocity)
    F_drag = -q_inf * Cd * A_ref * v_unit

    return F_drag

def get_dynamic_pressure(velocity_body, alt_km, time_str):
    T_inf, rho, m_particle, r_specific = get_atmospheric_condition(time_str, alt_km)
    v_mag = np.linalg.norm(velocity_body)
    return 0.5 * rho * v_mag ** 2

def compute_analytical_prism_step(v_body, sim_data, params):
    lx, ly, lz = params['lx'], params['ly'], params['lz']
    sigma_N = sim_data["sigma_N"]
    sigma_T = sim_data["sigma_T"]

    alt_km = sim_data['alt_km']
    time_str = sim_data['time_str']
    T_inf, rho, m_particle, r_specific = get_atmospheric_condition(time_str, alt_km)
    T_wall = sim_data['T_wall']

    f_ca, f_cs, f_cn, _ = compute_analytical_prism_coefficients(
        lx, ly, lz, v_body, sigma_N, sigma_T,
        T_inf, T_wall, m_particle, A_ref=1.0
    )
    v_mag = np.linalg.norm(v_body)
    q_inf = 0.5 * rho * v_mag ** 2
    return np.array([f_ca, f_cs, f_cn]) * q_inf

def compute_analytical_prism_coefficients(lx: float, ly: float, lz: float, v_body: np.ndarray,
                                          sigma_n, sigma_t,
                                          temp_inf, temp_wall, m_particle,
                                          A_ref=None):
    """Analytical solution for rectangular prism"""
    if A_ref is None:
        A_ref = ly * lz

    v_inf = np.linalg.norm(v_body)
    v_body_unit = v_body / np.linalg.norm(v_body)
    
    # 6 faces
    faces = {
        'x_pos': {'normal': np.array([1, 0, 0]), 'area': ly * lz, 'pos': np.array([lx * 0.5, 0.0, 0.0])},
        'x_neg': {'normal': np.array([-1, 0, 0]), 'area': ly * lz, 'pos': np.array([-lx * 0.5, 0.0, 0.0])},
        'y_pos': {'normal': np.array([0, 1, 0]), 'area': lx * lz, 'pos': np.array([0.0, ly * 0.5, 0.0])},
        'y_neg': {'normal': np.array([0, -1, 0]), 'area': lx * lz, 'pos': np.array([0.0, -ly * 0.5, 0.0])},
        'z_pos': {'normal': np.array([0, 0, 1]), 'area': lx * ly, 'pos': np.array([0.0, 0.0, lz * 0.5])},
        'z_neg': {'normal': np.array([0, 0, -1]), 'area': lx * ly, 'pos': np.array([0.0, 0.0, -lz * 0.5])},
    }

    F_total_body = np.zeros(3)
    T_total_body = np.zeros(3)
    for face_name, face_data in faces.items():
        normal = face_data['normal']
        area = face_data['area']
        pos = face_data['pos']
        cos_theta = np.dot(v_body_unit, normal)

        if cos_theta > 0:
            cn, ct = compute_coefficients_schaaf(cos_theta, v_inf, sigma_n, sigma_t,
                                                 temp_inf, temp_wall, m_particle)
            v_parallel = v_body_unit - cos_theta * normal
            v_parallel_mag = np.linalg.norm(v_parallel)

            if v_parallel_mag > 1e-10:
                tangent = v_parallel / v_parallel_mag
            else:
                tangent = np.zeros(3)

            F_normal = cn * area * normal
            F_tangential = ct * area * tangent
            F_total_body += F_normal + F_tangential
            T_total_body += np.cross(pos,  F_normal + F_tangential)

    C_A = F_total_body[0] / A_ref
    C_S = F_total_body[1] / A_ref
    C_N = F_total_body[2] / A_ref
    Cd = np.linalg.norm(F_total_body) / A_ref
    return C_A, C_S, C_N, Cd

# ============================================================================
# ANALYTICAL SOLUTION - Analytic Free Molecular Aerodynamics  for Rapid Propagation of Resident Space Objects
# ============================================================================
def compute_sentman_coefficients(cos_theta, s, alpha_E, T_w, T_inf):
    """
    Sentman model  C_p (pressure) and C_tau (shear)

    Parameters:
    -----------
    cos_theta : np.ndarray
        Coseno del ángulo de incidencia
    s : float
        Speed ratio = v_inf / v_m
    alpha_E : float
        Energy accommodation coefficient (0 a 1)
        α = 1.0 → diffuse reflection (complete accommodation)
        α = 0.0 → specular reflection (no accommodation)
    T_w : float
        Wall temperature [K]
    T_inf : float
        Free stream temperature [K]
    """
    sqrt_pi = np.sqrt(np.pi)
    cos_theta = np.abs(cos_theta)

    exp_term = np.exp(-s ** 2 * cos_theta ** 2)
    erf_term = erf(s * cos_theta)

    # C_p (Pressure coefficient) - Ecuación (6) del paper Sentman
    term1 = (cos_theta ** 2 + 1 / (2 * s ** 2)) * (1 + erf_term)

    term2 = (cos_theta / (s * sqrt_pi)) * exp_term

    term3 = 0.5 * np.sqrt(2 / 3) * (1 + alpha_E * (T_w / T_inf - 1))

    term4 = sqrt_pi * cos_theta * (1 + erf_term) + (1 / s) * exp_term

    C_p = term1 + term2 + term3 * term4

    sin_theta = np.sqrt(np.maximum(0, 1 - cos_theta ** 2))

    C_tau = sin_theta * cos_theta * (
            (1 + erf_term) +
            (sin_theta / (s * sqrt_pi)) * exp_term
    )

    return C_p, C_tau


def compute_sphere_drag_sentman(s, alpha_E, T_w, T_inf):
    """
    Sentman model for sphere drag coefficient in free-molecular flow

    Parameters:
    -----------
    s : float
        Speed ratio = V_inf / v_m where v_m = sqrt(2*R*T_inf)
    alpha_E : float
        Energy accommodation coefficient (0 to 1)
    T_w : float
        Wall temperature [K]
    T_inf : float
        Freestream temperature [K]

    Returns:
    --------
    C_D : float
        Drag coefficient
    """
    sqrt_pi = np.sqrt(np.pi)

    # Incident molecular flux contribution
    exp_term = np.exp(-s ** 2)
    erf_term = erf(s)

    C_D_incident = (2 / (sqrt_pi * s ** 3)) * (
            exp_term + s * sqrt_pi * (0.5 + s ** 2) * erf_term
    )

    # Reflected/re-emitted contribution with accommodation
    C_D_reflected = np.sqrt(np.pi / 2) * (1 / s ** 2) * (
            1 + alpha_E * (T_w / T_inf - 1)
    )

    C_D = C_D_incident + C_D_reflected

    return C_D


def get_sphere_drag_coefficient(s, T_ratio, sigma_N, sigma_T):
    """
    CLL drag coefficient for a sphere in free molecular flow

    Parameters:
    -----------
    s : float
        Speed ratio (v_inf / v_m)
    T_ratio : float
        Temperature ratio (T_wall / T_inf)
    sigma_N : float
        Normal momentum accommodation coefficient (0 to 1)
    sigma_T : float
        Tangential momentum accommodation coefficient (0 to 1)

    Returns:
    --------
    Cd : float
        Drag coefficient

    Reference:
    ----------
    Your provided equation - CLL model for sphere
    """
    s2 = s ** 2
    s3 = s ** 3
    s4 = s ** 4

    exp_s2 = np.exp(-s2)
    sqrt_pi = np.sqrt(np.pi)
    erf_s = erf(s)
    sqrt_Tw_Tinf = np.sqrt(T_ratio)

    # First line of the equation
    term1 = (2.0 - sigma_N + sigma_T) * (
            0.5 +
            0.5 * erf_s * (1.0 + 1.0 / s2 - 1.0 / (4.0 * s4)) +
            ((1.0 + 2.0 * s2) * exp_s2) / (4.0 * s3 * sqrt_pi)
    )

    # Second line of the equation
    term2 = (sigma_N / (3.0 * s)) * sqrt_Tw_Tinf * (1.0 + erf_s)

    term3 = (2.0 - sigma_N) / (2.0 * s2)

    term4 = (sigma_N / (6.0 * s4)) * (1.0 + (2.0 * s2 - 1.0) * exp_s2) * sqrt_Tw_Tinf

    Cd = term1 + term2 + term3 + term4

    return Cd


def compute_analytical_nplate_step(v_body, sim_data, faces):
    """N-plate drag force and torque for arbitrary face list.

    Parameters:
    -----------
    v_body : np.ndarray (3,)
        Flow velocity in body frame (= -v_eci for body=inertial)
    sim_data : dict
        Must contain sigma_N, sigma_T, alt_km, time_str, T_wall
    faces : list of dict
        Each dict has 'normal' (3,), 'area' (scalar), 'pos' (3,).
        Units must match mesh (mm for 6U).

    Returns:
    --------
    F_total, T_total : np.ndarray (3,), np.ndarray (3,)
        Force and torque in mesh units (multiply by unit_force/unit_torque for SI).
    """
    sigma_N = sim_data["sigma_N"]
    sigma_T = sim_data["sigma_T"]
    alt_km = sim_data['alt_km']
    time_str = sim_data['time_str']
    T_wall = sim_data['T_wall']

    T_inf, rho, m_particle, _ = get_atmospheric_condition(time_str, alt_km)
    v_mag = np.linalg.norm(v_body)
    if v_mag < 1e-6:
        return np.zeros(3), np.zeros(3)
    v_unit = v_body / v_mag
    q_inf = 0.5 * rho * v_mag ** 2

    F_total = np.zeros(3)
    T_total = np.zeros(3)

    for face in faces:
        normal = face['normal']
        area = face['area']
        pos = face['pos']
        cos_theta = np.dot(v_unit, normal)

        if cos_theta > 0:
            cn, ct = compute_coefficients_schaaf(
                cos_theta, v_mag, sigma_N, sigma_T,
                T_inf, T_wall, m_particle
            )
            v_par = v_unit - cos_theta * normal
            v_par_mag = np.linalg.norm(v_par)
            tangent = v_par / v_par_mag if v_par_mag > 1e-10 else np.zeros(3)

            F_face = q_inf * area * (cn * normal + ct * tangent)
            F_total += F_face
            T_total += np.cross(pos, F_face)

    return F_total, T_total

if __name__ == '__main__':
    pass
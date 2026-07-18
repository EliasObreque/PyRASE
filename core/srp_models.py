"""
Created by Elias Obreque
Date: 07/10/2025
email: els.obrq@gmail.com
"""
import numpy as np


def compute_srp_lambert_model(res_prop, r_inout, com_m, diffuse, spec, p_srp=4.56e-6):
    # === Ray-tracing outputs (already filtered) ===
    hits     = res_prop['hit_points']           # (N,3), mm
    px_w     = res_prop['pixel_width']          # mm
    px_h     = res_prop['pixel_height']         # mm
    ray_dir  = r_inout         #
    cos_th   = res_prop['cos_th']
    normal_cell = res_prop['cell_normal']

    px_area = (px_w * px_h)
    # Lever arm for torque (about mesh center)
    r_m   = hits - com_m                      # (N,3)

    # Projected area assignment per-hit.
    A_proj = px_area                            # (scalar)

    # === SRP (Lambert + specular ideal simplified) ===
    # Using projected area to the beam (constant per hit in this setup): A_proj = px_area
    # Example: Force per hit: F_s = P_srp * A_proj * [ diffuse * d + 2(spec*cos + (diffuse/3)) * n ]
    # Real equation: https://www.researchgate.net/publication/319875059_USING_SPHERICAL_HARMONICS_TO_MODEL_SOLAR_RADIATION_PRESSURE_ACCELERATIONS
    # and https://hanspeterschaub.info/PapersPrivate/Kenneally2020.pdf
    F_s = p_srp * A_proj * ((1 - spec) * ray_dir + (2.0 * (spec * cos_th - diffuse / 3.0))[:, None] * normal_cell)

    T_s = np.cross(r_m, F_s)

    # === Sums ===
    F_srp_total  = F_s.sum(axis=0)
    T_srp_total  = T_s.sum(axis=0)
    return F_srp_total, T_srp_total, F_s, T_s


def compute_spherical_srp_model(r_inout, cr, a_proj_2d_sphere, p_srp=4.56e-6):
    return p_srp * a_proj_2d_sphere * r_inout * cr


def spherical_srp_force(sun_direction_body, sim_data, A_ref):
    """
    Compute SRP force using spherical model

    Parameters:
    -----------
    sun_direction_body : np.ndarray (3,)
        Sun direction unit vector in body frame
    sim_data : dict
        Simulation parameters
    A_ref : float
        Reference area [m^2]

    Returns:
    --------
    F_srp : np.ndarray (3,)
        SRP force [N]
    """
    P_SRP = 4.56e-6  # N/m^2

    # Reflection coefficients
    spec = sim_data['spec_srp']
    diffuse = sim_data['diffuse_srp']

    # Radiation pressure coefficient
    Cr = 1 + spec + 2 * diffuse / 3

    # SRP force
    F_srp = P_SRP * A_ref * Cr * sun_direction_body

    return F_srp

def compute_analytical_nplate_srp_step(sun_dir, sim_data, faces, p_srp=4.56e-6):
    """N-plate SRP force and torque for arbitrary face list.

    Parameters:
    -----------
    sun_dir : np.ndarray (3,)
        Sun direction unit vector in body frame
    sim_data : dict
        Must contain spec_srp, diffuse_srp
    faces : list of dict
        Each dict has 'normal' (3,), 'area' (scalar), 'pos' (3,).
    p_srp : float
        Solar radiation pressure at 1 AU [N/m^2]

    Returns:
    --------
    F_total, T_total : np.ndarray (3,), np.ndarray (3,)
    """
    spec = sim_data['spec_srp']
    diffuse = sim_data['diffuse_srp']

    sun_unit = sun_dir / np.linalg.norm(sun_dir)
    F_total = np.zeros(3)
    T_total = np.zeros(3)

    for face in faces:
        normal = face['normal']
        area = face['area']
        pos = face['pos']
        cos_theta = np.dot(sun_unit, normal)

        if cos_theta > 0:
            F_face = p_srp * area * cos_theta * (
                (1.0 - spec) * sun_unit +
                2.0 * (spec * cos_theta + diffuse / 3.0) * normal
            )
            F_total += F_face
            T_total += np.cross(pos, F_face)

    return F_total, T_total


if __name__ == '__main__':
    pass
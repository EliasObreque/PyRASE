#!/usr/bin/env python3
"""
Local validation script — runs on laptop without HPC.
Tests each new component independently, then runs a short propagation
with fast models only (no GT ray-tracing).

Run from project root:
    python simulations/test_local.py
"""
import sys, os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PASS = 0
FAIL = 0

def check(name, condition, detail=""):
    global PASS, FAIL
    if condition:
        PASS += 1
        print(f"  ✓ {name}")
    else:
        FAIL += 1
        print(f"  ✗ {name}  — {detail}")


def test_satellite_geometries():
    print("\n=== 1. satellite_geometries ===")
    from models.satellite_geometries import get_sat

    mesh, meta = get_sat("6u_deploy")
    check("mesh loads", mesh is not None)
    check("mesh has cells", mesh.n_cells > 0, f"n_cells={mesh.n_cells}")
    check("nplate_faces_m in meta", 'nplate_faces_m' in meta)
    check("18 faces", len(meta['nplate_faces_m']) == 18, f"got {len(meta['nplate_faces_m'])}")
    check("A_ref_m2 in meta", 'A_ref_m2' in meta)
    check("I_body in meta", 'I_body' in meta)
    check("I_body shape", meta['I_body'].shape == (3, 3))
    check("I_body symmetric", np.allclose(meta['I_body'], meta['I_body'].T, atol=1e-12))
    check("I_body positive definite", np.all(np.linalg.eigvalsh(meta['I_body']) > 0))
    check("com_m in meta", 'com_m' in meta)
    check("mass = 12", meta['mass'] == 12.0)

    I = meta['I_body']
    print(f"  I diag: [{I[0,0]:.4f}, {I[1,1]:.4f}, {I[2,2]:.4f}] kg·m²")
    print(f"  CoM: {meta['com_m']} m")

    # Face areas (SI) should sum to total surface area in m²
    total_area = sum(f['area'] for f in meta['nplate_faces_m'])
    body_area = 2*(200*100 + 200*300 + 100*300) * 1e-6  # 6 faces, mm² -> m²
    panel_area = 2 * (2*(192*300) + 2*(4*300) + 2*(192*4)) * 1e-6
    expected = body_area + panel_area
    check("total face area (SI)", abs(total_area - expected) < 1e-6,
          f"got {total_area:.6f}, expected {expected:.6f}")
    return mesh, meta


def test_quaternion_utilities():
    print("\n=== 2. Quaternion utilities ===")
    from core.orbit_propagation import quat_multiply, quat_to_dcm, quat_derivative

    # Identity quaternion
    q_id = np.array([1, 0, 0, 0.0])
    C = quat_to_dcm(q_id)
    check("identity DCM", np.allclose(C, np.eye(3), atol=1e-12))

    # 90° about z: q = [cos45, 0, 0, sin45]
    q_z90 = np.array([np.cos(np.pi/4), 0, 0, np.sin(np.pi/4)])
    C = quat_to_dcm(q_z90)
    check("DCM is orthogonal", np.allclose(C @ C.T, np.eye(3), atol=1e-12))
    check("det(DCM) = 1", abs(np.linalg.det(C) - 1.0) < 1e-12)

    # v_eci = [1,0,0] -> v_body should rotate
    v_body = C @ np.array([1, 0, 0.0])
    check("90° z rotation maps x", np.allclose(v_body, [0, -1, 0], atol=1e-10),
          f"got {v_body}")

    # q * q_conj = identity
    q_conj = np.array([q_z90[0], -q_z90[1], -q_z90[2], -q_z90[3]])
    q_prod = quat_multiply(q_z90, q_conj)
    check("q * q_conj = [1,0,0,0]", np.allclose(q_prod, [1, 0, 0, 0], atol=1e-12))

    # dq/dt at identity with omega_z
    dq = quat_derivative(q_id, np.array([0, 0, 1.0]))
    check("dq/dt shape", dq.shape == (4,))
    check("dq/dt at identity", np.allclose(dq, [0, 0, 0, 0.5], atol=1e-12),
          f"got {dq}")


def test_gravity_gradient():
    print("\n=== 3. Gravity gradient torque ===")
    from core.orbit_propagation import gravity_gradient_torque, MU_EARTH, R_EARTH

    I = np.diag([0.15, 0.14, 0.09])
    r_body = np.array([0, 0, 1.0])  # nadir pointing
    r_mag = R_EARTH + 500e3

    T_gg = gravity_gradient_torque(r_body, I, r_mag)
    check("T_gg shape", T_gg.shape == (3,))
    # When r_body is along a principal axis, cross(r, I*r) = 0
    check("nadir aligned -> zero torque", np.allclose(T_gg, 0, atol=1e-20))

    # Off-axis should give non-zero
    r_off = np.array([1, 0, 1.0]) / np.sqrt(2)
    T_off = gravity_gradient_torque(r_off, I, r_mag)
    check("off-axis -> non-zero", np.linalg.norm(T_off) > 0)
    print(f"  GG torque (off-axis): {T_off} N·m")


def test_rk4():
    print("\n=== 4. RK4 integrator ===")
    from core.orbit_propagation import propagate_rk4

    # Test: dy/dt = -y, y(0) = 1 => y(t) = exp(-t)
    def deriv_exp(t, y, params):
        return -y

    t, y = propagate_rk4(deriv_exp, np.array([1.0]), 0, 1.0, 0.01,
                          {'desc': 'test'}, save_every=10)

    y_exact = np.exp(-t)
    max_err = np.max(np.abs(y[:, 0] - y_exact))
    check("exponential decay", max_err < 1e-8, f"max error = {max_err:.2e}")
    check("output length", len(t) == 11, f"got {len(t)}")  # 100 steps / 10 + 1

    # Test: circular orbit (should conserve energy)
    from core.orbit_propagation import orbital_derivatives, MU_EARTH, R_EARTH
    a = R_EARTH + 400e3
    v = np.sqrt(MU_EARTH / a)
    state0 = np.array([a, 0, 0, 0, v, 0.0])

    params = {'model_type': 'nominal_j2', 'sim_data': {'jd': 2457041.5},
              'include_drag': False, 'include_srp': False, 'include_j2': False,
              'desc': 'orbit test'}

    T_orb = 2 * np.pi * np.sqrt(a**3 / MU_EARTH)
    t, y = propagate_rk4(orbital_derivatives, state0, 0, T_orb, 1.0,
                          params, save_every=10)

    r_final = np.linalg.norm(y[-1, :3])
    v_final = np.linalg.norm(y[-1, 3:])
    energy_0 = 0.5 * v**2 - MU_EARTH / a
    energy_f = 0.5 * v_final**2 - MU_EARTH / r_final
    check("orbit energy conservation",
          abs(energy_f - energy_0) / abs(energy_0) < 1e-8,
          f"dE/E = {abs(energy_f-energy_0)/abs(energy_0):.2e}")
    check("orbit closes (r)", abs(r_final - a) / a < 1e-6,
          f"dr/a = {abs(r_final-a)/a:.2e}")


def test_nplate_drag(meta):
    print("\n=== 5. N-plate drag step ===")
    from core.drag_models import compute_analytical_nplate_step

    sim_data = {
        "sigma_N": 0.8, "sigma_T": 0.5, "T_wall": 300.0,
        "alt_km": 350, "time_str": "2015-01-19 00:00:00",
        "spec_srp": 0.2, "diffuse_srp": 0.6,
    }

    v_body = np.array([0, 0, -7500.0])  # flow in -z
    F, T = compute_analytical_nplate_step(v_body, sim_data, meta['nplate_faces_m'])

    check("F is finite", np.all(np.isfinite(F)))
    check("T is finite", np.all(np.isfinite(T)))
    check("F_z < 0 (drag opposes motion)", F[2] < 0, f"F={F}")
    # For -z flow, the z=300 face (top) is hit, F should be mainly in -z
    check("|Fz| >> |Fx|, |Fy|", abs(F[2]) > 10 * max(abs(F[0]), abs(F[1])),
          f"F={F}")
    print(f"  F = {F}")
    print(f"  T = {T}")

    # Rotate flow to +x: should hit +x face of body + panel edges
    v_body_x = np.array([7500.0, 0, 0])
    Fx, Tx = compute_analytical_nplate_step(v_body_x, sim_data, meta['nplate_faces_m'])
    check("Fx > 0 for +x flow", Fx[0] > 0, f"Fx={Fx}")


def test_nplate_srp(meta):
    print("\n=== 6. N-plate SRP step ===")
    from core.srp_models import compute_analytical_nplate_srp_step

    sim_data = {"spec_srp": 0.2, "diffuse_srp": 0.6}

    sun_dir = np.array([1.0, 0, 0])  # sun from +x
    F, T = compute_analytical_nplate_srp_step(sun_dir, sim_data, meta['nplate_faces_m'])

    check("F_srp is finite", np.all(np.isfinite(F)))
    check("F_srp_x > 0 (pushed by sun)", F[0] > 0, f"F={F}")
    print(f"  F_srp = {F}")
    print(f"  T_srp = {T}")


def test_short_propagation(mesh, meta):
    print("\n=== 7. Short orbit propagation (N-plate + Spherical, 60s) ===")
    from core.orbit_propagation import orbital_derivatives, propagate_rk4, MU_EARTH, R_EARTH

    alt_km = 350
    a = R_EARTH + alt_km * 1e3
    v = np.sqrt(MU_EARTH / a)
    state0 = np.array([a, 0, 0, 0, v, 0.0])

    sim_data = {
        "sigma_N": 0.8, "sigma_T": 0.5, "T_wall": 300.0,
        "spec_srp": 0.2, "diffuse_srp": 0.6,
        "alt_km": alt_km, "time_str": "2015-01-19 00:00:00",
        "v_inf": v, "jd": 2457041.5,
    }

    # N-plate
    params_np = {
        'model_type': 'nplate', 'mass': 12.0, 'A_ref': meta['A_ref_m2'],
        'nplate_faces': meta['nplate_faces_m'],
        'include_drag': True, 'include_srp': False, 'include_j2': False,
        'sim_data': sim_data.copy(),
        'desc': 'Nplate test',
    }
    t_np, y_np = propagate_rk4(orbital_derivatives, state0, 0, 60, 0.1,
                                params_np, save_every=10)
    r_np = np.linalg.norm(y_np[-1, :3])
    check("nplate: orbit decays", r_np < a, f"dr = {(r_np-a):.2f} m")

    # Spherical
    params_sp = {
        'model_type': 'spherical', 'mass': 12.0, 'A_ref': meta['A_ref_m2'],
        'include_drag': True, 'include_srp': False, 'include_j2': False,
        'sim_data': sim_data.copy(),
        'desc': 'Sph test',
    }
    t_sp, y_sp = propagate_rk4(orbital_derivatives, state0, 0, 60, 0.1,
                                params_sp, save_every=10)
    r_sp = np.linalg.norm(y_sp[-1, :3])
    check("spherical: orbit decays", r_sp < a, f"dr = {(r_sp-a):.2f} m")

    print(f"  N-plate  dr = {(r_np - a)*1000:.4f} mm after 60s")
    print(f"  Spherical dr = {(r_sp - a)*1000:.4f} mm after 60s")


def test_attitude_propagation(mesh, meta):
    print("\n=== 8. Short attitude propagation (N-plate, 10s) ===")
    from core.orbit_propagation import attitude_derivatives, propagate_rk4

    state0 = np.array([1.0, 0, 0, 0, 0.01, 0, 0])  # small omega_x

    sim_data = {
        "sigma_N": 0.8, "sigma_T": 0.5, "T_wall": 300.0,
        "spec_srp": 0.2, "diffuse_srp": 0.6,
        "alt_km": 350, "time_str": "2015-01-19 00:00:00",
        "v_inf": 7500, "jd": 2457041.5,
    }

    params = {
        'model_type': 'nplate', 'mass': 12.0,
        'I_body': meta['I_body'], 'alt_km': 350,
        'nplate_faces': meta['nplate_faces_m'],
        'include_drag': True, 'include_srp': False, 'include_gg': False,
        'sim_data': sim_data.copy(),
        'desc': 'Att test',
    }

    t, y = propagate_rk4(attitude_derivatives, state0, 0, 10, 0.01,
                          params, save_every=10)

    q_final = y[-1, :4]
    q_norm = np.linalg.norm(q_final)
    check("quaternion norm ≈ 1", abs(q_norm - 1) < 1e-6, f"|q| = {q_norm}")
    check("attitude changed", not np.allclose(y[-1], state0, atol=1e-8))
    print(f"  q final: {q_final}")
    print(f"  ω final: {y[-1, 4:]} rad/s")


def main():
    global PASS, FAIL

    print("=" * 60)
    print("Pyrase Local Validation")
    print("=" * 60)

    mesh, meta = test_satellite_geometries()
    test_quaternion_utilities()
    test_gravity_gradient()
    test_rk4()
    test_nplate_drag(meta)
    test_nplate_srp(meta)
    test_short_propagation(mesh, meta)
    test_attitude_propagation(mesh, meta)

    print(f"\n{'='*60}")
    print(f"RESULTS: {PASS} passed, {FAIL} failed")
    print(f"{'='*60}")
    return FAIL


if __name__ == '__main__':
    sys.exit(main())
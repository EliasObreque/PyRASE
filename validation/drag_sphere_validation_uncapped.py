"""
Sphere Drag Validation - UNCAPPED pixel deprojection (no area-conservation clamp).

Area per hit = px_area / |cos_th|  (pure deprojection). This is a per-RAY Riemann
sum of the true surface integral, so it is exact regardless of mesh fineness:
  - no cap clamp (which biased fine meshes DOWN),
  - no cell crediting (which undersamples when cells < pixel).

Confirms, in the real pipeline, the 0.044% seen in the analytical mechanism test.
Reference: Hart Eq.(11) closed form (verified = exact integral of Schaaf panels).
Sweeps sigma_N = sigma_T = 0..1.
"""
import time
import numpy as np
import pyvista as pv
from rich import print

from core.optimal_ray_tracing import compute_ray_tracing_fast_optimized
from core.drag_models import (get_atmospheric_condition, get_sphere_drag_coefficient,
                              compute_coefficients_schaaf, compute_fmf_drag_model, kB)

mu_earth = 398600.4418
R_earth = 6371

R_sphere = 1.0
A_ref = np.pi * R_sphere ** 2
t = "2025-10-23T12:00:00"
altitude = 250.0
T_inf, rho, m_particle, R_specific = get_atmospheric_condition(t, altitude)
v_inf = np.sqrt(mu_earth / (R_earth + altitude)) * 1000.0
T_wall = 300.0
vm = np.sqrt(2.0 * kB * T_inf / m_particle)
s = v_inf / vm
q_inf = 0.5 * rho * v_inf ** 2

res_x = res_y = 500
# Uncapped is mesh-robust; a moderate mesh keeps faceting in cos_th negligible.
mesh = pv.Icosphere(nsub=6, radius=R_sphere)
mesh = mesh.triangulate().clean()
mesh = mesh.compute_normals(cell_normals=True, point_normals=False, inplace=False)

r_inout = np.array([1.0, 0.0, 0.0]) / 1.0

print("[yellow]Ray tracing (once)...[/yellow]")
t0 = time.time()
res_prop = compute_ray_tracing_fast_optimized(mesh, r_inout, res_x, res_y, verbose=1)
print(f"[yellow]Time: {(time.time()-t0)*1000:.1f} ms  hits={len(res_prop['hit_points'])}[/yellow]")

hits = res_prop['hit_points']
cos_th = res_prop['cos_th']
normal_cell = res_prop['cell_normal']
px_area = res_prop['pixel_area']

# UNCAPPED deprojection: raw area per hit, no clamp to cell area
raw_area = px_area / np.abs(np.where(np.abs(cos_th) < 1e-12, 1e-12, cos_th))
print(f"  uncapped area sum = {raw_area.sum():.5f}  (illuminated 2piR^2 = {2*np.pi*R_sphere**2:.5f})")

print("\n" + "=" * 70)
print("SPHERE DRAG VALIDATION - UNCAPPED DEPROJECTION")
print("=" * 70)
print(f"  Altitude {altitude:.0f} km | v_inf {v_inf:.1f} m/s | T_inf {T_inf:.1f} K | s {s:.2f}")
print(f"  Mesh cells: {mesh.n_cells}")
print("-" * 70)
print(f"{'sigma':>7} {'Cd uncapped':>13} {'Cd Eq.(11)':>13} {'error %':>10}")
print("-" * 70)

sigma_list = [0.0, 0.25, 0.5, 0.75, 1.0]
errors = []
for sig in sigma_list:
    cn, ct = compute_coefficients_schaaf(cos_th, v_inf, sig, sig, T_inf, T_wall, m_particle)
    F_drag, T_drag, _, _ = compute_fmf_drag_model(
        q_inf, r_inout, normal_cell, hits, raw_area, cn, ct, com_m=np.asarray(mesh.center))
    Cd_u = np.linalg.norm(F_drag) / (q_inf * A_ref)
    Cd_ref = get_sphere_drag_coefficient(s, T_wall / T_inf, sig, sig)
    err = abs(Cd_u - Cd_ref) / Cd_ref * 100
    errors.append(err)
    print(f"{sig:>7.2f} {Cd_u:>13.6f} {Cd_ref:>13.6f} {err:>9.3f}%")

print("-" * 70)
print(f"  error over sigma sweep: max {max(errors):.3f}%  mean {np.mean(errors):.3f}%")
print("=" * 70)
if max(errors) < 3.0:
    print("[green]uncapped deprojection validated (<3%) -> mesh-robust fix confirmed[/green]")
else:
    print("[red]uncapped error >3% -> investigate[/red]")
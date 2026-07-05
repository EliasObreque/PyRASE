# -*- coding: utf-8 -*-
"""
Micro-benchmark: cost of regenerating the Aqua B GT via the cell-based path.

Answers, with numbers, whether regenerating Aqua with use_cell_based_drag=True
fits before the deadline:
  - how much ensure_mesh_resolution inflates the cell count (Aqua is already
    fine, so this should be small)
  - per-sample time (ray trace + cell-based drag) on the refined mesh
  - per-sample time (ray trace only) on the ORIGINAL mesh, i.e. what the biased
    GT run already cost, for direct comparison
  - extrapolation to N samples

Run from repo root:
    python scripts/bench_aqua_cellbased.py --stl ./models/Aqua+(B).stl --n-samples 20000
"""
import argparse
import time
import numpy as np
import pyvista as pv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.optimal_ray_tracing import compute_ray_tracing_fast_optimized
from core.compute_perturbation_data import ensure_mesh_resolution, compute_drag_cell_based

try:
    from core.sphere_points_test import halton_sphere
except Exception:
    def halton_sphere(n):
        v = np.random.randn(n, 3)
        return v / np.linalg.norm(v, axis=1, keepdims=True)


def build_sim_data(alt_km=400.0):
    v_inf = np.sqrt(398600.4 / (6371 + alt_km)) * 1000.0
    return {
        "v_inf": v_inf,
        "alt_km": alt_km,
        "time_str": "2025-10-23T12:00:00",
        "sigma_N": 0.8,
        "sigma_T": 0.5,
        "T_wall": 300.0,
    }


def load_aqua(stl_path):
    mesh = pv.get_reader(stl_path).read()
    mesh = mesh.triangulate()
    mesh.rotate_y(180, inplace=True)
    return mesh


def timeit(fn, *a, **k):
    t0 = time.perf_counter()
    out = fn(*a, **k)
    return out, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stl', default='./models/Aqua+(B).stl')
    ap.add_argument('--res', type=int, default=750)
    ap.add_argument('--n-samples', type=int, default=20000,
                    help='target GT sample count for extrapolation')
    ap.add_argument('--n-bench', type=int, default=5,
                    help='directions timed for the per-sample estimate')
    args = ap.parse_args()

    mesh = load_aqua(args.stl)
    n0 = mesh.n_cells
    mesh = mesh.clean()                 # drop degenerate / zero-area faces
    n1 = mesh.n_cells

    mesh_ref, t_ens = timeit(ensure_mesh_resolution, mesh, args.res, args.res)
    n2 = mesh_ref.n_cells

    sim_data = build_sim_data()
    dirs = halton_sphere(args.n_bench)

    rt_ref, rt_orig, drag_t = [], [], []
    dll_ok = True
    for r in dirs:
        r = r / np.linalg.norm(r)
        # refined mesh: ray trace + cell-based drag (the regeneration path)
        rp, dt = timeit(compute_ray_tracing_fast_optimized, mesh_ref, r,
                        args.res, args.res, verbose=0)
        rt_ref.append(dt)
        try:
            _, dt2 = timeit(compute_drag_cell_based, mesh_ref, rp, sim_data)
            drag_t.append(dt2)
        except Exception as e:
            dll_ok = False
        # original mesh: ray trace only (what the biased GT already cost)
        _, dt3 = timeit(compute_ray_tracing_fast_optimized, mesh, r,
                        args.res, args.res, verbose=0)
        rt_orig.append(dt3)

    rt_ref = np.array(rt_ref); rt_orig = np.array(rt_orig)
    drag_t = np.array(drag_t) if drag_t else np.array([0.0])
    per_sample = rt_ref.mean() + drag_t.mean()

    print("=" * 72)
    print(f"Aqua B cell-based regeneration cost   res={args.res}x{args.res}")
    print("-" * 72)
    print(f"  cells raw STL           : {n0}")
    print(f"  cells after clean()     : {n1}  (removed {n0-n1} degenerate)")
    print(f"  cells after ensure_res  : {n2}  ({n2/n1:.2f}x)")
    print(f"  ensure_mesh_resolution  : {t_ens:.1f} s (one-time)")
    print("-" * 72)
    print(f"  ray trace / dir (refined)  : {rt_ref.mean()*1000:.0f} ms")
    print(f"  ray trace / dir (original) : {rt_orig.mean()*1000:.0f} ms   <- old GT cost")
    if dll_ok:
        print(f"  cell-based drag / dir      : {drag_t.mean()*1000:.0f} ms")
    else:
        print(f"  cell-based drag / dir      : SKIPPED (density DLL not loaded)")
    print(f"  PER SAMPLE (refined path)  : {per_sample*1000:.0f} ms")
    print("-" * 72)
    total_s = t_ens + per_sample * args.n_samples
    old_s = rt_orig.mean() * args.n_samples
    print(f"  extrapolation to {args.n_samples} samples:")
    print(f"     cell-based regen : {total_s/3600:.2f} h  ({total_s/60:.0f} min)")
    print(f"     (old biased run  : ~{old_s/3600:.2f} h ray-trace-only, for reference)")
    print(f"     overhead vs old  : {(rt_ref.mean()/rt_orig.mean()-1)*100:+.0f}% per ray-trace")
    print("=" * 72)


if __name__ == '__main__':
    main()
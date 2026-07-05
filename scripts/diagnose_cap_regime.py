# -*- coding: utf-8 -*-
"""
Diagnose whether the pixel-deprojection + area-conservation cap method
(compute_ray_perturbation_step / area_proj) is IN REGIME for a given mesh.

The cap is only valid when mesh cells are much larger than the ray-tracing
pixel footprint. When cells are comparable to or smaller than the pixel, the
cap clamps interior cells (not just the limb) and biases the drag area DOWN.

Metric (definitive): per direction, fraction of area the cap removes
    clamped_fraction = 1 - sum(area_proj) / sum(px_area / |cos_th|)
Aggregated over sampled flow directions. Also reports cell-area vs pixel-area
statistics. No density DLL needed (ray tracing + geometry only).

Run from the repo root:
    python scripts/diagnose_cap_regime.py --geometry 6u
    python scripts/diagnose_cap_regime.py --geometry aqua --stl ./models/Aqua+(B).stl
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pyvista as pv

from core.optimal_ray_tracing import compute_ray_tracing_fast_optimized
from core.sphere_points_test import halton_sphere



def pixel_area(mesh, res_x, res_y):
    """px_area exactly as in compute_ray_tracing_fast_optimized."""
    xmin, xmax, ymin, ymax, zmin, zmax = mesh.bounds
    max_extent = np.sqrt((xmax - xmin) ** 2 + (ymax - ymin) ** 2 + (zmax - zmin) ** 2)
    plane_size = max_extent * 1.1
    pw = plane_size / (res_x - 1)
    ph = plane_size / (res_y - 1)
    return pw * ph


def load_6u():
    from models.satellite_geometries import get_sat
    mesh, meta = get_sat("6u_deploy")
    mesh.points = mesh.points * 1e-3
    return mesh


def load_aqua(stl_path):
    mesh = pv.get_reader(stl_path).read()
    mesh = mesh.triangulate()
    mesh.rotate_y(180, inplace=True)
    return mesh


def cell_stats(mesh, px_area):
    areas = np.asarray(mesh.compute_cell_sizes(length=False, volume=False)['Area'])
    return {
        'n_cells': mesh.n_cells,
        'px_area': px_area,
        'median': np.median(areas),
        'min': areas.min(),
        'max': areas.max(),
        'frac_below_px': float(np.mean(areas < px_area)),
        'frac_below_2px': float(np.mean(areas < 2 * px_area)),
        'median_over_px': np.median(areas) / px_area,
    }


def clamped_fractions(mesh, res_x, res_y, dirs, px_area):
    out = []
    for r in dirs:
        r = r / np.linalg.norm(r)
        rp = compute_ray_tracing_fast_optimized(mesh, r, res_x, res_y, verbose=0)
        cos_th = np.abs(rp['cos_th'])
        cos_th = np.where(cos_th < 1e-12, 1e-12, cos_th)
        uncapped = (px_area / cos_th).sum()      # pure deprojection (Riemann sum -> true illuminated area)
        capped = np.asarray(rp['area_proj']).sum()
        out.append(1.0 - capped / uncapped)
    return np.array(out)


def verdict(mean_clamp):
    if mean_clamp < 0.02:
        return "IN REGIME  -> cap is faithful; GT unbiased"
    if mean_clamp < 0.05:
        return "BORDERLINE -> small downward bias; check against cell-based"
    return "OUT OF REGIME -> cap biases area DOWN; regenerate GT with use_cell_based_drag=True"


def run(mesh, res_x, res_y, n_dirs, label):
    px = pixel_area(mesh, res_x, res_y)
    cs = cell_stats(mesh, px)
    dirs = halton_sphere(n_dirs)
    cf = clamped_fractions(mesh, res_x, res_y, dirs, px)

    print("=" * 72)
    print(f"{label}   res={res_x}x{res_y}")
    print("-" * 72)
    print(f"  cells                : {cs['n_cells']}")
    print(f"  pixel area           : {cs['px_area']:.4e}  (mesh units^2)")
    print(f"  cell area median/min : {cs['median']:.4e} / {cs['min']:.4e}")
    print(f"  median cell / pixel  : {cs['median_over_px']:.2f}x")
    print(f"  cells smaller than 1 px : {cs['frac_below_px']*100:.1f}%")
    print(f"  cells smaller than 2 px : {cs['frac_below_2px']*100:.1f}%")
    print("-" * 72)
    print(f"  clamped-area fraction over {n_dirs} directions:")
    print(f"     mean {cf.mean()*100:.2f}%   max {cf.max()*100:.2f}%   min {cf.min()*100:.2f}%")
    print("-" * 72)
    print(f"  VERDICT: {verdict(cf.mean())}")
    print("=" * 72)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--geometry', choices=['6u', 'aqua'], required=True)
    ap.add_argument('--stl', default='./models/Aqua+(B).stl',
                    help='STL path for --geometry aqua')
    ap.add_argument('--res', type=int, default=None,
                    help='override resolution (default 500 for 6u, 750 for aqua)')
    ap.add_argument('--n-dirs', type=int, default=30,
                    help='number of flow directions sampled (default 30)')
    args = ap.parse_args()

    if args.geometry == '6u':
        mesh = load_6u()
        res = args.res or 500
        run(mesh, res, res, args.n_dirs, "6U deploy (GT was cap method)")
    else:
        mesh = load_aqua(args.stl)
        res = args.res or 750
        run(mesh, res, res, args.n_dirs, "Aqua B full STL (GT was cap method)")


if __name__ == '__main__':
    main()
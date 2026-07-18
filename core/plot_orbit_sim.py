#!/usr/bin/env python3
"""
Post-processing plots for orbit simulations (sim_01, sim_03).

Reuses the paper style from core.monitor.

Usage:
    python core/plot_orbit_sim.py sim_01_drag_force drag --config 7
    python core/plot_orbit_sim.py sim_03_srp_force srp --config 20 --alt 500
    python core/plot_orbit_sim.py sim_05_coupled drag --config df7_dt7_sf7_st7
"""
import os
import re
import glob
import pickle
import argparse

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from mpl_toolkits.mplot3d.art3d import Line3DCollection

from monitor import (get_hill_frame_ON, compute_position_error,
                          compute_velocity_error, clean_formatter)

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times"],
    "font.size": 14,
    "axes.titlesize": 14,
    "axes.labelsize": 14,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 14,
    "figure.titlesize": 14,
    "mathtext.fontset": "stix",
    "mathtext.rm": "Times New Roman",
})

PALETTE = ['#D87F7F', '#A4B86E', '#6B8CD4']
POS_FLOOR = 1e-4   # m
VEL_FLOOR = 1e-7   # m/s
NEW_DATA = "cubesat_6u_deploy_data_500_sample_50000"
SIM_BASE = "results/simulations"


def load_results(data_dir):
    """Load all pickle files from a sim/altitude directory."""
    results = {}
    for pkl_path in sorted(glob.glob(os.path.join(data_dir, "*.pkl"))):
        name = os.path.splitext(os.path.basename(pkl_path))[0]
        with open(pkl_path, 'rb') as f:
            results[name] = pickle.load(f)
    return results


def load_altitudes(folder):
    """Map {alt_int: results} from altitude subfolders ({alt}km)."""
    alt_data = {}
    for sub in sorted(os.listdir(folder)):
        path = os.path.join(folder, sub)
        if not os.path.isdir(path):
            continue
        m = re.match(r'(\d+(?:\.\d+)?)km$', sub)
        if m is None:
            continue
        res = load_results(path)
        if res:
            alt_data[int(float(m.group(1)))] = res
    if not alt_data:
        m = re.match(r'(\d+(?:\.\d+)?)km$', os.path.basename(os.path.normpath(folder)))
        if m is not None:
            res = load_results(folder)
            if res:
                alt_data[int(float(m.group(1)))] = res
    return alt_data


def get_ann_seeds(results):
    """Extract ANN seed arrays, return (t, states_list)."""
    seeds = []
    t_ann = None
    for name, data in sorted(results.items()):
        if name.startswith('ann_seed_'):
            seeds.append(data['states'])
            if t_ann is None:
                t_ann = data['t']
    return t_ann, seeds


def print_error_table(folder):
    """Print final propagation error vs ground truth for each model and altitude."""
    alt_data = load_altitudes(folder)
    altitudes = sorted(alt_data.keys())
    if not altitudes:
        print(f"No altitude data found in {folder}")
        return

    print(f"\nFinal error vs ground truth: {folder}")
    for a in altitudes:
        results = alt_data[a]
        gt = results.get('ground_truth')
        if gt is None:
            continue
        r_gt = gt['states'][:, :3]
        v_gt = gt['states'][:, 3:6]
        print(f"\nALTITUDE: {a} km")

        for model, label in [('spherical', 'SPHERICAL'), ('nplate', 'N-PLATE')]:
            if model in results:
                st = results[model]['states']
                n = min(len(r_gt), len(st))
                perr = compute_position_error(r_gt[:n], st[:n, :3])
                verr = compute_velocity_error(v_gt[:n], st[:n, 3:6])
                print(f"  {label:<10} pos final: {perr[-1]/1000:.4f} km   |   "
                      f"vel final: {verr[-1]:.6f} m/s")

        t_ann, seeds = get_ann_seeds(results)
        if seeds:
            n = min(len(r_gt), min(len(s) for s in seeds))
            perr = np.array([compute_position_error(r_gt[:n], s[:n, :3])[-1] for s in seeds])
            verr = np.array([compute_velocity_error(v_gt[:n], s[:n, 3:6])[-1] for s in seeds])
            print(f"  {'ANN':<10} pos final: {perr.mean()/1000:.4f} +/- {perr.std()/1000:.4f} km   |   "
                  f"vel final: {verr.mean():.6f} +/- {verr.std():.6f} m/s   (mean +/- 1sigma over seeds)")

def plot_error(folder, pert, log_scale=True, save_path=None):
    """Position and velocity error vs GT, all available altitudes, monitor style."""
    if save_path is None:
        save_path = os.path.join(folder, 'pos_vel_error.png')

    alt_data = load_altitudes(folder)
    altitudes = sorted(alt_data.keys())
    if not altitudes:
        print(f"No altitude data found in {folder}; skipping error plot")
        return
    colors_alt = {a: PALETTE[i % len(PALETTE)] for i, a in enumerate(altitudes)}

    fig, (ax_pos, ax_vel) = plt.subplots(2, 1, figsize=(6, 6))

    plotted = False
    for a in altitudes:
        results = alt_data[a]
        c = colors_alt[a]
        gt = results.get('ground_truth')
        if gt is None:
            continue
        r_gt = gt['states'][:, :3]
        v_gt = gt['states'][:, 3:6]
        t_gt = gt['t']

        # ANN: mean +/- 1 sigma over seeds
        t_ann, seeds = get_ann_seeds(results)
        if seeds:
            n = min(len(r_gt), min(len(s) for s in seeds))
            perr = np.array([compute_position_error(r_gt[:n], s[:n, :3]) for s in seeds])
            verr = np.array([compute_velocity_error(v_gt[:n], s[:n, 3:6]) for s in seeds])
            pm, ps = perr.mean(axis=0), perr.std(axis=0)
            vm, vs = verr.mean(axis=0), verr.std(axis=0)
            th = t_ann[:n] / 3600
            ax_pos.plot(th, pm, '-', color=c, linewidth=1.5)
            ax_pos.fill_between(th, pm - ps, pm + ps, color=c, alpha=0.2)
            ax_vel.plot(th, vm, '-', color=c, linewidth=1.5)
            ax_vel.fill_between(th, vm - vs, vm + vs, color=c, alpha=0.2)
            plotted = True
            # print(np.isnan(perr).any(), np.isinf(perr).any(), perr.min())
            #
            # # DEBUG: locate exact zeros in the position error, per seed
            # for si in range(perr.shape[0]):
            #     zt = np.where(perr[si] == 0.0)[0]
            #     zt_nonzero = zt[zt > 0]
            #     print(f"seed {si}: n={perr.shape[1]} len_s={len(seeds[si])} "
            #           f"zeros_total={zt.size} zeros_after_t0={zt_nonzero.size} "
            #           f"min_nonzero={perr[si][perr[si] > 0].min() if (perr[si] > 0).any() else 'all-zero'}")
            #     if zt_nonzero.size:
            #         print(f"   t[h] of zeros after t0: {t_ann[zt_nonzero[:10]] / 3600}")

        # N-plate
        if 'nplate' in results:
            st = results['nplate']['states']
            n = min(len(r_gt), len(st))
            ax_pos.plot(t_gt[:n] / 3600, compute_position_error(r_gt[:n], st[:n, :3]),
                        '-.', color=c, linewidth=1.5)
            ax_vel.plot(t_gt[:n] / 3600, compute_velocity_error(v_gt[:n], st[:n, 3:6]),
                        '-.', color=c, linewidth=1.5)
            plotted = True

        # Spherical
        if 'spherical' in results:
            st = results['spherical']['states']
            n = min(len(r_gt), len(st))
            ax_pos.plot(t_gt[:n] / 3600, compute_position_error(r_gt[:n], st[:n, :3]),
                        '--', color=c, linewidth=1.5)
            ax_vel.plot(t_gt[:n] / 3600, compute_velocity_error(v_gt[:n], st[:n, 3:6]),
                        '--', color=c, linewidth=1.5)
            plotted = True

    if not plotted:
        print(f"No comparable model data (need ground_truth + another model) in {folder}")
        plt.close(fig)
        return

    ax_pos.set_xlabel('Time [hours]')
    ax_pos.set_ylabel('Position Error [m]')
    if log_scale:
        ax_pos.set_yscale("log")
        ax_pos.set_ylim(POS_FLOOR, ax_pos.get_ylim()[1])
    ax_pos.minorticks_on()
    ax_pos.grid(which='major', linestyle='-', alpha=0.8)
    ax_pos.grid(which='minor', linestyle=':', alpha=0.5)

    ax_vel.set_xlabel('Time [hours]')
    ax_vel.set_ylabel('Velocity Error [m/s]')
    if log_scale:
        ax_vel.set_yscale("log")
        ax_vel.set_ylim(VEL_FLOOR, ax_vel.get_ylim()[1])
    ax_vel.minorticks_on()
    ax_vel.grid(which='major', linestyle='-', alpha=0.8)
    ax_vel.grid(which='minor', linestyle=':', alpha=0.5)

    model_handles = [
        Line2D([0], [0], color='black', linestyle='-', label='ANN'),
        Line2D([0], [0], color='black', linestyle='-.', label='N-plate'),
        Line2D([0], [0], color='black', linestyle='--', label='Spherical'),
    ]
    ax_pos.legend(handles=model_handles, loc="lower right")
    ax_vel.legend(handles=model_handles, loc="lower right")

    alt_handles = [Line2D([0], [0], color=colors_alt[a], lw=2, label=f'{a} km')
                   for a in altitudes]
    fig.legend(handles=alt_handles, loc='upper center', ncol=3,
               bbox_to_anchor=(0.5, 0.14), frameon=True, title='Altitude')

    plt.tight_layout()
    plt.subplots_adjust(top=0.95, bottom=0.22)
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"Error comparison plot saved to: {save_path}")


def _model_track(results, model):
    """Return (t, states) for a model; ANN is the mean over seeds."""
    if model == 'ann':
        t_ann, seeds = get_ann_seeds(results)
        if not seeds:
            return None, None
        n = min(len(s) for s in seeds)
        states = np.mean([s[:n] for s in seeds], axis=0)
        return t_ann[:n], states
    if model in results:
        return results[model]['t'], results[model]['states']
    return None, None


def plot_hill_frame(folder, pert, alt, models, save_path):
    """Relative position in Hill frame, one 3D panel per model."""
    alt_data = load_altitudes(folder)
    results = alt_data.get(alt)
    if results is None:
        print(f"Altitude {alt} km not available in {folder}; skipping Hill frame")
        return
    if 'ground_truth' not in results:
        print(f"No ground_truth at {alt} km; skipping Hill frame")
        return

    gt = results['ground_truth']
    r_true = gt['states'][:, :3]
    v_true = gt['states'][:, 3:6]
    t_gt = gt['t']

    labels = {'spherical': 'Spherical Model', 'nplate': 'N-plate Model',
              'ann': 'ANN Model'}

    ncols = len(models)
    fig = plt.figure(figsize=(min(10, 4 * ncols), 5))

    lc_list = []
    for i, model in enumerate(models):
        ax = fig.add_subplot(1, ncols, i + 1, projection='3d')

        t_m, states = _model_track(results, model)
        if states is None:
            ax.set_title(labels.get(model, model))
            continue
        n = min(len(r_true), len(states))
        rel_pos = states[:n, :3] - r_true[:n]
        rho = np.array([get_hill_frame_ON(r_c, v_c) @ r_d
                        for r_d, r_c, v_c in zip(rel_pos, r_true[:n], v_true[:n])]) / 1000

        points = rho.reshape(-1, 1, 3)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)
        lc = Line3DCollection(segments, cmap='GnBu', linewidth=1.5)
        lc.set_array(t_gt[:n - 1] / 3600)
        ax.add_collection(lc)
        lc_list.append(lc)

        pad = 0.1
        for axis_name, idx in [('x', 0), ('y', 1), ('z', 2)]:
            dmin, dmax = rho[:, idx].min(), rho[:, idx].max()
            margin = max((dmax - dmin) * pad, 1e-3)
            getattr(ax, f'set_{axis_name}lim')(dmin - margin, dmax - margin)

        ax.set_title(labels.get(model, model))
        ax.set_xlabel('Radial [km]')
        ax.set_ylabel('Along-track [km]')
        ax.set_zlabel('Cross-track [km]')

        for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
            axis.set_major_formatter(FuncFormatter(clean_formatter))

    if not lc_list:
        print(f"No model tracks to plot for Hill frame at {alt} km; skipping")
        plt.close(fig)
        return

    fig.subplots_adjust(left=0.01, right=0.93, bottom=0.22, wspace=0.14, top=0.93)
    cbar_ax = fig.add_axes([0.25, 0.15, 0.5, 0.03])
    cbar = fig.colorbar(lc_list[0], cax=cbar_ax, orientation='horizontal')
    cbar.set_label('Time [h]', labelpad=10)

    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"Hill frame saved to: {save_path}")


def main():
    parser = argparse.ArgumentParser(description="Plot orbit simulation results")
    parser.add_argument('sim', help='Simulation name (e.g. sim_01_drag_force)')
    parser.add_argument('pert', choices=['drag', 'srp'], help='Perturbation type')
    parser.add_argument('--config', required=True,
                        help='Config subfolder suffix, e.g. 7, 20, or df7_dt7_sf7_st7')
    parser.add_argument('--data', default=NEW_DATA,
                        help=f'Dataset folder name (default: {NEW_DATA})')
    parser.add_argument('--alt', type=int, default=None,
                        help='Altitude [km] for the Hill-frame plots (default: lowest available)')
    args = parser.parse_args()

    folder = os.path.join(SIM_BASE, args.data, args.sim, f"config_{args.config}")
    if not os.path.isdir(folder):
        print(f"Directory not found: {folder}")
        raise SystemExit(1)

    plot_error(folder, args.pert)
    print_error_table(folder)
    alt_data = load_altitudes(folder)
    if not alt_data:
        print(f"No altitude folders found in {folder}; skipping Hill-frame plots")
        plt.show()
        return

    alt = args.alt if args.alt in alt_data else min(alt_data.keys())
    if args.alt is not None and args.alt not in alt_data:
        print(f"Altitude {args.alt} km not found; using {alt} km instead")

    plot_hill_frame(folder, args.pert, alt, ['spherical', 'ann'],
                    os.path.join(folder, f'{alt}km_hill_spherical_ann.png'))
    plot_hill_frame(folder, args.pert, alt, ['nplate', 'ann'],
                    os.path.join(folder, f'{alt}km_hill_nplate_ann.png'))
    plot_hill_frame(folder, args.pert, alt, ['spherical', 'nplate', 'ann'],
                    os.path.join(folder, f'{alt}km_hill_all.png'))

    plt.show()


if __name__ == '__main__':
    main()
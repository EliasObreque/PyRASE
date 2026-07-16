#!/usr/bin/env python3
"""
Post-processing plots for attitude simulations (sim_02, sim_04).

Reuses the paper style from core.monitor (same layout/dimensions as the
orbit error plot).

Usage:
    python core/plot_attitude_sim.py sim_02_drag_torque drag --config 32
    python core/plot_attitude_sim.py sim_04_srp_torque srp --config 20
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
ATT_FLOOR = 1e-4     # deg
OMEGA_FLOOR = 1e-9   # rad/s
NEW_DATA = "cubesat_6u_deploy_data_500_sample_50000"
SIM_BASE = "results/simulations"


def load_results(data_dir):
    results = {}
    for pkl_path in sorted(glob.glob(os.path.join(data_dir, "*.pkl"))):
        name = os.path.splitext(os.path.basename(pkl_path))[0]
        with open(pkl_path, 'rb') as f:
            results[name] = pickle.load(f)
    return results


def load_altitudes(folder):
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
    seeds = []
    t_ann = None
    for name, data in sorted(results.items()):
        if name.startswith('ann_seed_'):
            seeds.append(data['states'])
            if t_ann is None:
                t_ann = data['t']
    return t_ann, seeds


def quat_angle_error(q_ref, q_test):
    """Angle between two quaternion arrays [w,x,y,z] in degrees."""
    dot = np.abs(np.sum(q_ref * q_test, axis=1))
    dot = np.clip(dot, 0, 1)
    return np.degrees(2 * np.arccos(dot))


def _qw_idx(n_state):
    """Return (quat_slice, omega_slice) by state width: 13 = coupled, else 7."""
    return (slice(6, 10), slice(10, 13)) if n_state >= 13 else (slice(0, 4), slice(4, 7))

def print_error_table(folder, t_max_h=None):
    """Print final attitude error vs ground truth for each model and altitude."""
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
        q_sl, w_sl = _qw_idx(gt['states'].shape[1])
        q_gt = gt['states'][:, q_sl]
        w_gt = gt['states'][:, w_sl]
        print(f"\nALTITUDE: {a} km")

        if 'nplate' in results:
            st = results['nplate']['states']
            n = min(len(q_gt), len(st))
            if t_max_h is not None:
                n = min(n, int(np.searchsorted(gt['t'], t_max_h * 3600.0, side='right')))
            aerr = quat_angle_error(q_gt[:n], st[:n, q_sl])
            werr = np.linalg.norm(st[:n, w_sl] - w_gt[:n], axis=1)
            print(f"  {'N-PLATE':<10} att final: {aerr[-1]:.4f} deg   |   "
                  f"|dw| final: {werr[-1]:.3e} rad/s")

        t_ann, seeds = get_ann_seeds(results)
        if seeds:
            n = min(len(q_gt), min(len(s) for s in seeds))
            if t_max_h is not None:
                n = min(n, int(np.searchsorted(t_ann, t_max_h * 3600.0, side='right')))
            aerr = np.array([quat_angle_error(q_gt[:n], s[:n, q_sl])[-1] for s in seeds])
            werr = np.array([np.linalg.norm(s[:n, w_sl] - w_gt[:n], axis=1)[-1] for s in seeds])
            print(f"  {'ANN':<10} att final: {aerr.mean():.4f} +/- {aerr.std():.4f} deg   |   "
                  f"|dw| final: {werr.mean():.3e} +/- {werr.std():.3e} rad/s   (mean +/- 1sigma over seeds)")

def plot_error(folder, pert, log_scale=True, save_path=None, t_max_h=None):
    """Attitude error and angular-velocity error vs GT, all available altitudes."""
    if save_path is None:
        save_path = os.path.join(folder, 'attitude_error.png')

    alt_data = load_altitudes(folder)
    altitudes = sorted(alt_data.keys())
    if not altitudes:
        print(f"No altitude data found in {folder}; skipping error plot")
        return
    colors_alt = {a: PALETTE[i % len(PALETTE)] for i, a in enumerate(altitudes)}

    fig, (ax_att, ax_w) = plt.subplots(2, 1, figsize=(6, 6))

    plotted = False
    for a in altitudes:
        results = alt_data[a]
        c = colors_alt[a]
        gt = results.get('ground_truth')
        if gt is None:
            continue
        q_sl, w_sl = _qw_idx(gt['states'].shape[1])
        q_gt = gt['states'][:, q_sl]
        w_gt = gt['states'][:, w_sl]
        t_gt = gt['t']

        # ANN: mean +/- 1 sigma over seeds
        t_ann, seeds = get_ann_seeds(results)
        if seeds:
            n = min(len(q_gt), min(len(s) for s in seeds))
            if t_max_h is not None:
                n = min(n, int(np.searchsorted(t_ann, t_max_h * 3600.0, side='right')))
            aerr = np.array([quat_angle_error(q_gt[:n], s[:n, q_sl]) for s in seeds])
            werr = np.array([np.linalg.norm(s[:n, w_sl] - w_gt[:n], axis=1) for s in seeds])
            am, as_ = aerr.mean(axis=0), aerr.std(axis=0)
            wm, ws = werr.mean(axis=0), werr.std(axis=0)
            th = t_ann[:n] / 3600
            ax_att.plot(th, am, '-', color=c, linewidth=1.5)
            ax_att.fill_between(th, am - as_, am + as_, color=c, alpha=0.2)
            ax_w.plot(th, wm, '-', color=c, linewidth=1.5)
            ax_w.fill_between(th, wm - ws, wm + ws, color=c, alpha=0.2)
            plotted = True

        # N-plate
        if 'nplate' in results:
            st = results['nplate']['states']
            n = min(len(q_gt), len(st))
            if t_max_h is not None:
                n = min(n, int(np.searchsorted(t_gt, t_max_h * 3600.0, side='right')))
            ax_att.plot(t_gt[:n] / 3600, quat_angle_error(q_gt[:n], st[:n, q_sl]),
                        '--', color=c, linewidth=1.5)
            ax_w.plot(t_gt[:n] / 3600, np.linalg.norm(st[:n, w_sl] - w_gt[:n], axis=1),
                      '--', color=c, linewidth=1.5)
            plotted = True

    if not plotted:
        print(f"No comparable model data (need ground_truth + another model) in {folder}")
        plt.close(fig)
        return

    ax_att.set_xlabel('Time [hours]')
    ax_att.set_ylabel('Attitude Error [deg]')
    if log_scale:
        ax_att.set_yscale("log")
        ax_att.set_ylim(ATT_FLOOR, ax_att.get_ylim()[1])
    ax_att.minorticks_on()
    ax_att.grid(which='major', linestyle='-', alpha=0.8)
    ax_att.grid(which='minor', linestyle=':', alpha=0.5)

    ax_w.set_xlabel('Time [hours]')
    ax_w.set_ylabel('$|\\Delta\\omega|$ [rad/s]')
    if log_scale:
        ax_w.set_yscale("log")
        ax_w.set_ylim(OMEGA_FLOOR, ax_w.get_ylim()[1])
    ax_w.minorticks_on()
    ax_w.grid(which='major', linestyle='-', alpha=0.8)
    ax_w.grid(which='minor', linestyle=':', alpha=0.5)

    model_handles = [
        Line2D([0], [0], color='black', linestyle='-', label='ANN'),
        Line2D([0], [0], color='black', linestyle='--', label='N-plate'),
    ]
    ax_att.legend(handles=model_handles, loc="lower right")
    ax_w.legend(handles=model_handles, loc="lower right")

    alt_handles = [Line2D([0], [0], color=colors_alt[a], lw=2, label=f'{a} km')
                   for a in altitudes]
    fig.legend(handles=alt_handles, loc='upper center', ncol=3,
               bbox_to_anchor=(0.5, 0.14), frameon=True, title='Altitude')

    plt.tight_layout()
    plt.subplots_adjust(top=0.95, bottom=0.22)
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"Attitude error plot saved to: {save_path}")


def main():
    parser = argparse.ArgumentParser(description="Plot attitude simulation results")
    parser.add_argument('sim', help='Simulation name (e.g. sim_02_drag_torque)')
    parser.add_argument('pert', choices=['drag', 'srp'], help='Perturbation type')
    parser.add_argument('--config', required=True,
                        help='Config subfolder suffix, e.g. 7, 32, or df7_dt7_sf7_st7')
    parser.add_argument('--data', default=NEW_DATA,
                        help=f'Dataset folder name (default: {NEW_DATA})')
    parser.add_argument('--t-max-h', type=float, default=1,
                        help='Truncate to first t_max_h hours before error/plot (default: full window)')
    args = parser.parse_args()

    folder = os.path.join(SIM_BASE, args.data, args.sim, f"config_{args.config}")
    if not os.path.isdir(folder):
        print(f"Directory not found: {folder}")
        raise SystemExit(1)

    plot_error(folder, args.pert, t_max_h=args.t_max_h)
    print_error_table(folder, t_max_h=args.t_max_h)
    plt.show()


if __name__ == '__main__':
    main()
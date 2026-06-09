#!/usr/bin/env python3
"""
Post-processing plots for orbit simulations (sim_01, sim_03).

Usage:
    python simulations/plot_orbit_sim.py results/simulations/sim_01_drag_force/350.0km
"""
import sys
import os
import glob
import pickle
import argparse

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times"],
    "font.size": 14,
    "axes.titlesize": 14,
    "axes.labelsize": 14,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 11,
    "figure.titlesize": 14,
    "mathtext.fontset": "stix",
    "mathtext.rm": "Times New Roman",
})

R_EARTH = 6378137.0  # m


def load_results(data_dir):
    """Load all pickle files from a sim/altitude directory."""
    results = {}
    for pkl_path in sorted(glob.glob(os.path.join(data_dir, "*.pkl"))):
        name = os.path.splitext(os.path.basename(pkl_path))[0]
        with open(pkl_path, 'rb') as f:
            results[name] = pickle.load(f)
    return results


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


def get_hill_frame(r, v):
    """RSW rotation matrix: r_hat (radial), s_hat (along-track), w_hat (cross-track)."""
    r_hat = r / np.linalg.norm(r)
    h = np.cross(r, v)
    w_hat = h / np.linalg.norm(h)
    s_hat = np.cross(w_hat, r_hat)
    return np.array([r_hat, s_hat, w_hat])


def plot_altitude(results, save_dir):
    """Altitude vs time for all models."""
    fig, ax = plt.subplots(figsize=(8, 5))

    colors = {'ground_truth': 'black', 'nplate': '#1f77b4', 'spherical': '#d62728'}
    labels = {'ground_truth': 'Ground Truth (Ray Tracing)', 'nplate': 'N-plate (18 faces)',
              'spherical': 'Spherical (CLL)'}
    zorders = {'ground_truth': 10, 'nplate': 5, 'spherical': 5}

    for name in ['ground_truth', 'nplate', 'spherical']:
        if name not in results:
            continue
        t = results[name]['t']
        states = results[name]['states']
        alt = np.linalg.norm(states[:, :3], axis=1) / 1000 - R_EARTH / 1000
        lw = 2.0 if name == 'ground_truth' else 1.5
        ax.plot(t / 60, alt, color=colors[name], label=labels[name],
                linewidth=lw, zorder=zorders[name])

    # ANN seeds: mean + band
    t_ann, seeds = get_ann_seeds(results)
    if seeds:
        alt_seeds = np.array([np.linalg.norm(s[:, :3], axis=1) / 1000 - R_EARTH / 1000
                              for s in seeds])
        mean = np.mean(alt_seeds, axis=0)
        std = np.std(alt_seeds, axis=0)
        ax.plot(t_ann / 60, mean, color='#2ca02c', label='ANN (mean, 5 seeds)',
                linewidth=1.5, zorder=7)
        ax.fill_between(t_ann / 60, mean - std, mean + std,
                        color='#2ca02c', alpha=0.2, label='ANN ($\\pm 1\\sigma$)')

    ax.set_xlabel('Time [min]')
    ax.set_ylabel('Altitude [km]')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_position_error(results, save_dir):
    """Position error magnitude vs GT for all models."""
    if 'ground_truth' not in results:
        print("No ground_truth found, skipping position error plot")
        return

    gt = results['ground_truth']['states']
    t_gt = results['ground_truth']['t']
    r_gt = gt[:, :3]

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = {'nplate': '#1f77b4', 'spherical': '#d62728'}
    labels = {'nplate': 'N-plate (18 faces)', 'spherical': 'Spherical (CLL)'}

    for name in ['nplate', 'spherical']:
        if name not in results:
            continue
        r_test = results[name]['states'][:, :3]
        n = min(len(r_gt), len(r_test))
        err = np.linalg.norm(r_gt[:n] - r_test[:n], axis=1)
        ax.plot(t_gt[:n] / 60, err, color=colors[name], label=labels[name], linewidth=1.5)

    # ANN seeds
    t_ann, seeds = get_ann_seeds(results)
    if seeds:
        n = min(len(r_gt), len(seeds[0]))
        err_seeds = np.array([np.linalg.norm(r_gt[:n] - s[:n, :3], axis=1) for s in seeds])
        mean = np.mean(err_seeds, axis=0)
        std = np.std(err_seeds, axis=0)
        ax.plot(t_ann[:n] / 60, mean, color='#2ca02c', label='ANN (mean)', linewidth=1.5)
        ax.fill_between(t_ann[:n] / 60, mean - std, mean + std,
                        color='#2ca02c', alpha=0.2, label='ANN ($\\pm 1\\sigma$)')

    ax.set_xlabel('Time [min]')
    ax.set_ylabel('Position Error [m]')
    ax.legend(loc='best')
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_rsw_error(results, save_dir):
    """RSW (Hill frame) position error components vs GT."""
    if 'ground_truth' not in results:
        print("No ground_truth found, skipping RSW plot")
        return

    gt = results['ground_truth']['states']
    t_gt = results['ground_truth']['t']
    r_gt = gt[:, :3]
    v_gt = gt[:, 3:6]

    comp_labels = ['Radial', 'Along-track', 'Cross-track']
    colors_model = {'nplate': '#1f77b4', 'spherical': '#d62728'}
    labels_model = {'nplate': 'N-plate', 'spherical': 'Spherical'}

    fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True)

    for name in ['nplate', 'spherical']:
        if name not in results:
            continue
        r_test = results[name]['states'][:, :3]
        n = min(len(r_gt), len(r_test))
        dr = r_test[:n] - r_gt[:n]

        rsw = np.array([get_hill_frame(r_gt[i], v_gt[i]) @ dr[i] for i in range(n)])

        for j, ax in enumerate(axes):
            ax.plot(t_gt[:n] / 60, rsw[:, j], color=colors_model[name],
                    label=labels_model[name], linewidth=1.5)

    # ANN seeds
    t_ann, seeds = get_ann_seeds(results)
    if seeds:
        n = min(len(r_gt), len(seeds[0]))
        rsw_all = []
        for s in seeds:
            dr = s[:n, :3] - r_gt[:n]
            rsw_s = np.array([get_hill_frame(r_gt[i], v_gt[i]) @ dr[i] for i in range(n)])
            rsw_all.append(rsw_s)
        rsw_all = np.array(rsw_all)  # (5, n, 3)
        mean = np.mean(rsw_all, axis=0)
        std = np.std(rsw_all, axis=0)

        for j, ax in enumerate(axes):
            ax.plot(t_ann[:n] / 60, mean[:, j], color='#2ca02c',
                    label='ANN (mean)', linewidth=1.5)
            ax.fill_between(t_ann[:n] / 60, mean[:, j] - std[:, j],
                            mean[:, j] + std[:, j], color='#2ca02c', alpha=0.2)

    for j, ax in enumerate(axes):
        ax.set_ylabel(f'{comp_labels[j]} [m]')
        ax.grid(True, alpha=0.3)
        if j == 0:
            ax.legend(loc='best')

    axes[-1].set_xlabel('Time [min]')
    plt.tight_layout()
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Plot orbit simulation results")
    parser.add_argument('data_dir', help='Path to results directory (e.g. results/simulations/sim_01_drag_force/350.0km)')
    args = parser.parse_args()

    if not os.path.isdir(args.data_dir):
        print(f"Directory not found: {args.data_dir}")
        sys.exit(1)

    results = load_results(args.data_dir)
    print(f"Loaded {len(results)} results from {args.data_dir}:")
    for name, data in results.items():
        n_pts = len(data['t'])
        elapsed = data.get('elapsed_s', 0)
        print(f"  {name}: {n_pts} points, {elapsed:.1f}s compute")

    plot_altitude(results, args.data_dir)
    plot_position_error(results, args.data_dir)
    # plot_rsw_error(results, args.data_dir)


if __name__ == '__main__':
    main()
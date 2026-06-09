#!/usr/bin/env python3
"""
Post-processing plots for attitude simulations (sim_02, sim_04).

Usage:
    python simulations/plot_attitude_sim.py results/simulations/sim_02_drag_torque/350.0km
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
    "axes.labelsize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 11,
    "mathtext.fontset": "stix",
})

COLORS = {'ground_truth': 'black', 'nplate': '#1f77b4', 'spherical': '#d62728'}
LABELS = {'ground_truth': 'Ground Truth', 'nplate': 'N-plate', 'spherical': 'Spherical'}


def load_results(data_dir):
    results = {}
    for pkl_path in sorted(glob.glob(os.path.join(data_dir, "*.pkl"))):
        name = os.path.splitext(os.path.basename(pkl_path))[0]
        with open(pkl_path, 'rb') as f:
            results[name] = pickle.load(f)
    return results


def get_ann_seeds(results):
    seeds = []
    t_ann = None
    for name, data in sorted(results.items()):
        if name.startswith('ann_seed_'):
            seeds.append(data['states'])
            if t_ann is None:
                t_ann = data['t']
    return t_ann, seeds


def quat_to_euler(q):
    """Quaternion [w,x,y,z] to Euler angles [roll, pitch, yaw] in degrees."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    roll = np.degrees(np.arctan2(2*(w*x + y*z), 1 - 2*(x**2 + y**2)))
    pitch = np.degrees(np.arcsin(np.clip(2*(w*y - z*x), -1, 1)))
    yaw = np.degrees(np.arctan2(2*(w*z + x*y), 1 - 2*(y**2 + z**2)))
    return roll, pitch, yaw


def quat_angle_error(q_ref, q_test):
    """Angle between two quaternion arrays [deg]."""
    dot = np.abs(np.sum(q_ref * q_test, axis=1))
    dot = np.clip(dot, 0, 1)
    return np.degrees(2 * np.arccos(dot))


def plot_euler_angles(results, save_dir):
    fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
    labels_comp = ['Roll', 'Pitch', 'Yaw']

    for name in ['ground_truth', 'nplate']:
        if name not in results:
            continue
        t = results[name]['t']
        q = results[name]['states'][:, :4]
        roll, pitch, yaw = quat_to_euler(q)
        for j, (ax, ang) in enumerate(zip(axes, [roll, pitch, yaw])):
            lw = 2.0 if name == 'ground_truth' else 1.5
            ax.plot(t / 60, ang, color=COLORS[name], label=LABELS[name],
                    linewidth=lw)

    t_ann, seeds = get_ann_seeds(results)
    if seeds:
        euler_seeds = []
        for s in seeds:
            r, p, y = quat_to_euler(s[:, :4])
            euler_seeds.append(np.column_stack([r, p, y]))
        euler_seeds = np.array(euler_seeds)
        mean = np.mean(euler_seeds, axis=0)
        std = np.std(euler_seeds, axis=0)
        for j, ax in enumerate(axes):
            ax.plot(t_ann / 60, mean[:, j], color='#2ca02c', label='ANN (mean)',
                    linewidth=1.5)
            ax.fill_between(t_ann / 60, mean[:, j] - std[:, j],
                            mean[:, j] + std[:, j], color='#2ca02c', alpha=0.2)

    for j, ax in enumerate(axes):
        ax.set_ylabel(f'{labels_comp[j]} [deg]')
        ax.grid(True, alpha=0.3)
        if j == 0:
            ax.legend(loc='best')
    axes[-1].set_xlabel('Time [min]')
    plt.tight_layout()
    plt.show()


def plot_angular_velocity(results, save_dir):
    fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
    labels_comp = ['$\\omega_x$', '$\\omega_y$', '$\\omega_z$']

    for name in ['ground_truth', 'nplate']:
        if name not in results:
            continue
        t = results[name]['t']
        omega = results[name]['states'][:, 4:7]
        for j, ax in enumerate(axes):
            lw = 2.0 if name == 'ground_truth' else 1.5
            ax.plot(t / 60, omega[:, j], color=COLORS[name], label=LABELS[name],
                    linewidth=lw)

    t_ann, seeds = get_ann_seeds(results)
    if seeds:
        omega_seeds = np.array([s[:, 4:7] for s in seeds])
        mean = np.mean(omega_seeds, axis=0)
        std = np.std(omega_seeds, axis=0)
        for j, ax in enumerate(axes):
            ax.plot(t_ann / 60, mean[:, j], color='#2ca02c', label='ANN (mean)',
                    linewidth=1.5)
            ax.fill_between(t_ann / 60, mean[:, j] - std[:, j],
                            mean[:, j] + std[:, j], color='#2ca02c', alpha=0.2)

    for j, ax in enumerate(axes):
        ax.set_ylabel(f'{labels_comp[j]} [rad/s]')
        ax.grid(True, alpha=0.3)
        if j == 0:
            ax.legend(loc='best')
    axes[-1].set_xlabel('Time [min]')
    plt.tight_layout()
    plt.show()


def plot_attitude_error(results, save_dir):
    if 'ground_truth' not in results:
        return

    gt = results['ground_truth']['states']
    t_gt = results['ground_truth']['t']
    q_gt = gt[:, :4]
    w_gt = gt[:, 4:7]

    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)

    for name in ['nplate']:
        if name not in results:
            continue
        q_test = results[name]['states'][:, :4]
        w_test = results[name]['states'][:, 4:7]
        n = min(len(q_gt), len(q_test))
        ang_err = quat_angle_error(q_gt[:n], q_test[:n])
        w_err = np.linalg.norm(w_test[:n] - w_gt[:n], axis=1)
        axes[0].plot(t_gt[:n] / 60, ang_err, color=COLORS[name],
                     label=LABELS[name], linewidth=1.5)
        axes[1].plot(t_gt[:n] / 60, w_err, color=COLORS[name],
                     label=LABELS[name], linewidth=1.5)

    t_ann, seeds = get_ann_seeds(results)
    if seeds:
        n = min(len(q_gt), len(seeds[0]))
        ang_seeds = np.array([quat_angle_error(q_gt[:n], s[:n, :4]) for s in seeds])
        w_seeds = np.array([np.linalg.norm(s[:n, 4:7] - w_gt[:n], axis=1) for s in seeds])

        ang_mean = np.mean(ang_seeds, axis=0)
        ang_std = np.std(ang_seeds, axis=0)
        w_mean = np.mean(w_seeds, axis=0)
        w_std = np.std(w_seeds, axis=0)

        axes[0].plot(t_ann[:n] / 60, ang_mean, color='#2ca02c',
                     label='ANN (mean)', linewidth=1.5)
        axes[0].fill_between(t_ann[:n] / 60, ang_mean - ang_std,
                             ang_mean + ang_std, color='#2ca02c', alpha=0.2)
        axes[1].plot(t_ann[:n] / 60, w_mean, color='#2ca02c',
                     label='ANN (mean)', linewidth=1.5)
        axes[1].fill_between(t_ann[:n] / 60, w_mean - w_std,
                             w_mean + w_std, color='#2ca02c', alpha=0.2)

    axes[0].set_ylabel('Attitude Error [deg]')
    axes[0].legend(loc='best')
    axes[0].grid(True, alpha=0.3)
    axes[1].set_ylabel('$|\\Delta\\omega|$ [rad/s]')
    axes[1].set_xlabel('Time [min]')
    axes[1].legend(loc='best')
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Plot attitude simulation results")
    parser.add_argument('data_dir', help='Path to results directory')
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

    plot_euler_angles(results, args.data_dir)
    plot_angular_velocity(results, args.data_dir)
    plot_attitude_error(results, args.data_dir)


if __name__ == '__main__':
    main()
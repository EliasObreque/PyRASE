#!/usr/bin/env python3
"""
Pareto plot: model size vs accuracy for ANN configuration selection.

Usage:
    python simulations/plot_pareto.py
    python simulations/plot_pareto.py cubesat_6u_deploy_data_500_sample_50000
"""
import sys
import os
import argparse
import numpy as np
import pandas as pd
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

LAYER_COLORS = {4: '#1f77b4', 6: '#2ca02c', 8: '#d62728', 10: '#9467bd', 12: '#8c564b', 16: '#e377c2'}


def compute_pareto_frontier(params, loss):
    """Return indices of Pareto-optimal points (min params, min loss)."""
    sorted_idx = np.argsort(params)
    pareto_idx = []
    best_loss = np.inf
    for i in sorted_idx:
        if loss[i] < best_loss:
            pareto_idx.append(i)
            best_loss = loss[i]
    return pareto_idx


def find_knee_point(p_params, p_loss):
    """Find knee using max perpendicular distance from first-to-last line.
    Works in normalized log-params / loss space."""
    if len(p_params) < 3:
        return 0

    # Normalize to [0,1] in log-params and loss
    x = np.log10(p_params)
    y = p_loss
    x_norm = (x - x.min()) / (x.max() - x.min() + 1e-15)
    y_norm = (y - y.min()) / (y.max() - y.min() + 1e-15)

    # Line from first (max loss, min params) to last (min loss, max params)
    p0 = np.array([x_norm[0], y_norm[0]])
    p1 = np.array([x_norm[-1], y_norm[-1]])
    line_vec = p1 - p0
    line_len = np.linalg.norm(line_vec)

    if line_len < 1e-15:
        return 0

    # Perpendicular distance from each point to the line
    dists = np.zeros(len(x_norm))
    for i in range(len(x_norm)):
        pt = np.array([x_norm[i], y_norm[i]])
        dists[i] = abs(np.cross(line_vec, p0 - pt)) / line_len

    return int(np.argmax(dists))


STATES = ['drag_f', 'drag_t', 'srp_f', 'srp_t']
STATE_LABELS = {'drag_f': 'Drag Force', 'drag_t': 'Drag Torque',
                'srp_f': 'SRP Force', 'srp_t': 'SRP Torque'}
NEW_DATA = "cubesat_6u_deploy_data_500_sample_50000"
OPT_BASE = "results/optimization"


def plot_state(ax, csv_path, state, label_top=3):
    """Plot one state on the given axes. Returns (best_info, knee_info) dicts."""
    df = pd.read_csv(csv_path)

    params = df['parameters'].values
    loss = df['val_loss_mean'].values
    layers = df['layers'].values
    hidden = df['hidden'].values
    config_ids = df['config_id'].values

    for n_layers in sorted(df['layers'].unique()):
        mask = layers == n_layers
        color = LAYER_COLORS.get(n_layers, '#333333')
        sizes = 30 + hidden[mask] * 4
        ax.scatter(params[mask], loss[mask], c=color, s=sizes, alpha=0.7,
                   edgecolors='white', linewidth=0.5,
                   label=f'{n_layers}L', zorder=3)

    pareto_idx = compute_pareto_frontier(params, loss)
    p_params = params[pareto_idx]
    p_loss = loss[pareto_idx]
    p_cids = config_ids[pareto_idx]
    p_layers = layers[pareto_idx]
    p_hidden = hidden[pareto_idx]

    ax.plot(p_params, p_loss, 'k--', alpha=0.5, linewidth=1.2, zorder=2)

    knee_pi = find_knee_point(p_params, p_loss)
    best_pi = len(pareto_idx) - 1

    # Knee marker
    ax.scatter([p_params[knee_pi]], [p_loss[knee_pi]],
               c='#ff7f0e', s=200, marker='D', zorder=6, edgecolors='black',
               linewidth=1.2)
    knee_txt = f'C{p_cids[knee_pi]} ({p_layers[knee_pi]}L$\\times${p_hidden[knee_pi]}H, {p_params[knee_pi]}p)'
    ax.annotate(knee_txt, (p_params[knee_pi], p_loss[knee_pi]),
                textcoords="offset points", xytext=(-10, 20),
                fontsize=8, ha='center', fontweight='bold',
                arrowprops=dict(arrowstyle='->', color='#ff7f0e', lw=1.2),
                bbox=dict(boxstyle='round,pad=0.2', fc='#fff3e0', ec='#ff7f0e',
                          alpha=0.9))

    # Best marker
    ax.scatter([p_params[best_pi]], [p_loss[best_pi]],
               c='red', s=150, marker='*', zorder=5)
    best_txt = f'C{p_cids[best_pi]} ({p_layers[best_pi]}L$\\times${p_hidden[best_pi]}H, {p_params[best_pi]}p)'
    ax.annotate(best_txt, (p_params[best_pi], p_loss[best_pi]),
                textcoords="offset points", xytext=(10, 15),
                fontsize=8, ha='left', fontweight='bold',
                arrowprops=dict(arrowstyle='->', color='red', lw=1.2),
                bbox=dict(boxstyle='round,pad=0.2', fc='#ffebee', ec='red',
                          alpha=0.9))

    ax.set_xscale('log')
    ax.set_title(STATE_LABELS.get(state, state), fontweight='bold')
    ax.set_xlabel('Parameters')
    ax.set_ylabel('Val Loss (MAE)')
    ax.grid(True, alpha=0.3)

    best_info = {'config': p_cids[best_pi], 'layers': p_layers[best_pi],
                 'hidden': p_hidden[best_pi], 'params': p_params[best_pi],
                 'loss': p_loss[best_pi]}
    knee_info = {'config': p_cids[knee_pi], 'layers': p_layers[knee_pi],
                 'hidden': p_hidden[knee_pi], 'params': p_params[knee_pi],
                 'loss': p_loss[knee_pi]}
    return best_info, knee_info


def main():
    parser = argparse.ArgumentParser(description="Pareto plot: all 4 states")
    parser.add_argument('dataset', nargs='?', default=NEW_DATA,
                        help=f'Dataset folder name (default: {NEW_DATA})')
    parser.add_argument('--label-top', type=int, default=3,
                        help='Pareto configs to label per subplot (default: 3)')
    args = parser.parse_args()

    base = os.path.join(OPT_BASE, args.dataset)

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes = axes.flatten()

    # Add shared legend from first subplot
    handles_set = False

    print(f"\n{'='*70}")
    print(f"  PARETO ANALYSIS: {args.dataset}")
    print(f"{'='*70}")
    print(f"  {'State':<10s}  {'Best':<25s}  {'Knee':<25s}  {'Ratio':>6s}  {'Loss diff':>10s}")
    print(f"  {'-'*10}  {'-'*25}  {'-'*25}  {'-'*6}  {'-'*10}")

    for i, state in enumerate(STATES):
        csv_path = os.path.join(base, state, 'all_results.csv')
        if not os.path.exists(csv_path):
            print(f"  {state}: MISSING {csv_path}")
            axes[i].text(0.5, 0.5, f'{state}\nno data', ha='center', va='center',
                         transform=axes[i].transAxes)
            continue

        best, knee = plot_state(axes[i], csv_path, state, args.label_top)

        ratio = best['params'] / knee['params']
        loss_pct = (knee['loss'] - best['loss']) / best['loss'] * 100

        best_str = f"C{best['config']} {best['layers']}Lx{best['hidden']}H {best['params']}p"
        knee_str = f"C{knee['config']} {knee['layers']}Lx{knee['hidden']}H {knee['params']}p"
        print(f"  {state:<10s}  {best_str:<25s}  {knee_str:<25s}  {ratio:>5.1f}x  {loss_pct:>+9.1f}%")

    # Shared legend from first subplot
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=5, fontsize=10,
               bbox_to_anchor=(0.5, -0.02))

    print(f"{'='*70}\n")

    fig.suptitle(f'Model Complexity vs Accuracy', fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()

    save_path = os.path.join(base, 'pareto_analysis.png')
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"  Saved: {save_path}")

    plt.show()


if __name__ == '__main__':
    main()
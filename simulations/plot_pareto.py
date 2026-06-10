#!/usr/bin/env python3
"""
Pareto plot: model size vs accuracy for ANN configuration selection.

Usage:
    python simulations/plot_pareto.py results/optimization/.../drag_f/all_results.csv
"""
import sys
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


def main():
    parser = argparse.ArgumentParser(description="Pareto plot: params vs loss")
    parser.add_argument('csv_path', help='Path to all_results.csv')
    parser.add_argument('--label-top', type=int, default=5,
                        help='Number of Pareto configs to label (default: 5)')
    args = parser.parse_args()

    df = pd.read_csv(args.csv_path)
    state = args.csv_path.split('/')[-2] if '/' in args.csv_path else ''

    params = df['parameters'].values
    loss = df['val_loss_mean'].values
    layers = df['layers'].values
    hidden = df['hidden'].values
    config_ids = df['config_id'].values

    fig, ax = plt.subplots(figsize=(8, 6))

    # Scatter by layer count
    for n_layers in sorted(df['layers'].unique()):
        mask = layers == n_layers
        color = LAYER_COLORS.get(n_layers, '#333333')
        sizes = 30 + hidden[mask] * 4
        ax.scatter(params[mask], loss[mask], c=color, s=sizes, alpha=0.7,
                   edgecolors='white', linewidth=0.5,
                   label=f'{n_layers}L', zorder=3)

    # Pareto frontier
    pareto_idx = compute_pareto_frontier(params, loss)
    p_params = params[pareto_idx]
    p_loss = loss[pareto_idx]
    p_cids = config_ids[pareto_idx]
    p_layers = layers[pareto_idx]
    p_hidden = hidden[pareto_idx]

    ax.plot(p_params, p_loss, 'k--', alpha=0.5, linewidth=1.2, zorder=2,
            label='Pareto frontier')

    # Knee detection
    knee_pareto_idx = find_knee_point(p_params, p_loss)
    knee_global_idx = pareto_idx[knee_pareto_idx]

    # Best overall
    best_pareto_idx = len(pareto_idx) - 1
    best_global_idx = pareto_idx[best_pareto_idx]

    # Mark knee
    ax.scatter([p_params[knee_pareto_idx]], [p_loss[knee_pareto_idx]],
               c='#ff7f0e', s=250, marker='D', zorder=6, edgecolors='black',
               linewidth=1.2,
               label=f'Knee (C{p_cids[knee_pareto_idx]})')
    knee_txt = (f'C{p_cids[knee_pareto_idx]}\n'
                f'{p_layers[knee_pareto_idx]}L$\\times${p_hidden[knee_pareto_idx]}H\n'
                f'{p_params[knee_pareto_idx]}p')
    ax.annotate(knee_txt, (p_params[knee_pareto_idx], p_loss[knee_pareto_idx]),
                textcoords="offset points", xytext=(-60, 30),
                fontsize=10, ha='center', fontweight='bold',
                arrowprops=dict(arrowstyle='->', color='#ff7f0e', lw=1.5),
                bbox=dict(boxstyle='round,pad=0.3', fc='#fff3e0', ec='#ff7f0e',
                          alpha=0.9))

    # Mark best
    ax.scatter([p_params[best_pareto_idx]], [p_loss[best_pareto_idx]],
               c='red', s=200, marker='*', zorder=5,
               label=f'Best (C{p_cids[best_pareto_idx]})')
    best_txt = (f'C{p_cids[best_pareto_idx]}\n'
                f'{p_layers[best_pareto_idx]}L$\\times${p_hidden[best_pareto_idx]}H\n'
                f'{p_params[best_pareto_idx]}p')
    ax.annotate(best_txt, (p_params[best_pareto_idx], p_loss[best_pareto_idx]),
                textcoords="offset points", xytext=(15, 15),
                fontsize=10, ha='left', fontweight='bold',
                arrowprops=dict(arrowstyle='->', color='red', lw=1.5),
                bbox=dict(boxstyle='round,pad=0.3', fc='#ffebee', ec='red',
                          alpha=0.9))

    # Label remaining Pareto configs (skip knee and best)
    labeled = {knee_pareto_idx, best_pareto_idx}
    n_label = min(args.label_top, len(pareto_idx))
    count = 0
    for i in range(len(pareto_idx)):
        if i in labeled:
            continue
        if count >= n_label:
            break
        idx = pareto_idx[i]
        txt = f'C{config_ids[idx]}\n{layers[idx]}L$\\times${hidden[idx]}H\n{params[idx]}p'
        ax.annotate(txt, (params[idx], loss[idx]),
                    textcoords="offset points", xytext=(12, 8),
                    fontsize=9, ha='left',
                    arrowprops=dict(arrowstyle='->', color='gray', lw=0.8),
                    bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='gray',
                              alpha=0.8))
        count += 1

    ax.set_xlabel('Number of Parameters')
    ax.set_xscale('log')
    ax.set_ylabel('Validation Loss (MAE)')
    title = f'Model Complexity vs Accuracy'
    if state:
        title += f' ({state})'
    ax.set_title(title)
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    # Print summary
    print(f"\n{'='*60}")
    print(f"  {state.upper()} - Pareto Analysis")
    print(f"{'='*60}")
    print(f"  Best:  C{p_cids[best_pareto_idx]} | "
          f"{p_layers[best_pareto_idx]}L x {p_hidden[best_pareto_idx]}H | "
          f"{p_params[best_pareto_idx]} params | "
          f"loss={p_loss[best_pareto_idx]:.6f}")
    print(f"  Knee:  C{p_cids[knee_pareto_idx]} | "
          f"{p_layers[knee_pareto_idx]}L x {p_hidden[knee_pareto_idx]}H | "
          f"{p_params[knee_pareto_idx]} params | "
          f"loss={p_loss[knee_pareto_idx]:.6f}")
    ratio = p_params[best_pareto_idx] / p_params[knee_pareto_idx]
    loss_diff = (p_loss[knee_pareto_idx] - p_loss[best_pareto_idx]) / p_loss[best_pareto_idx] * 100
    print(f"  Knee is {ratio:.1f}x smaller, {loss_diff:.1f}% higher loss")
    print(f"{'='*60}\n")

    plt.show()


if __name__ == '__main__':
    main()
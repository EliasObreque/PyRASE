#!/usr/bin/env python3
"""
Post-processing plots for ANN optimization results.

Iterates over the four perturbation states (drag_f, drag_t, srp_f, srp_t) and
five training seeds, plotting training/validation/test metrics and model file
sizes (full checkpoint vs ESP32 export).

Usage:
    python core/plot_optimization.py --config 7
    python core/plot_optimization.py --config 7 --data cubesat_6u_deploy_data_500_sample_50000
    python core/plot_optimization.py --config 7 --recompute-metrics
"""
import os
import re
import sys
import csv
import pickle
import argparse

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

sys.path.insert(0, os.path.dirname(__file__))
from ann_tools import load_ann_model, prepare_data_for_training, get_predictions_unscaled

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times"],
    "font.size": 14,
    "axes.titlesize": 14,
    "axes.labelsize": 14,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 12,
    "figure.titlesize": 14,
    "mathtext.fontset": "stix",
    "mathtext.rm": "Times New Roman",
})

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
OPT_BASE = os.path.join(ROOT, 'results', 'optimization')
DATA_BASE = os.path.join(ROOT, 'results', 'data')
NEW_DATA = 'cubesat_6u_deploy_data_500_sample_50000'

STATES = ['drag_f', 'drag_t', 'srp_f', 'srp_t']
SEEDS = [0, 1, 2, 3, 4]
SPLIT_SEED = 42
PALETTE = ['#D87F7F', '#A4B86E', '#6B8CD4', '#C9A0DC']

STATE_LABELS = {
    'drag_f': 'Drag Force',
    'drag_t': 'Drag Torque',
    'srp_f': 'SRP Force',
    'srp_t': 'SRP Torque',
}

METRIC_LABELS = {
    'mse': 'MSE',
    'mae': 'MAE',
    'rmse': 'RMSE',
    'r2': r'$R^2$',
}

SPLIT_LABELS = {'train': 'Train', 'val': 'Validation', 'test': 'Test'}


def resolve_data_path(data_name):
    """Resolve dataset pickle path under results/data/."""
    candidates = [
        os.path.join(DATA_BASE, data_name),
        os.path.join(DATA_BASE, f'{data_name}.pkl'),
    ]
    if os.sep in data_name or data_name.startswith('.'):
        candidates.insert(0, os.path.join(ROOT, data_name))
    for path in candidates:
        if os.path.isfile(path):
            return path
    return None


def parse_config_info(config_dir):
    """Read hyperparameters from config_info.txt."""
    info_path = os.path.join(config_dir, 'config_info.txt')
    info = {}
    if not os.path.isfile(info_path):
        return info
    with open(info_path, 'r') as f:
        for line in f:
            m = re.match(r'^\s*(\w+)\s*:\s*(.+)$', line.strip())
            if m:
                key, val = m.group(1), m.group(2).strip()
                try:
                    info[key] = int(val) if val.isdigit() else float(val)
                except ValueError:
                    info[key] = val
    return info


def parse_esp32_params(esp32_path):
    """Extract trainable parameter count from model_esp32.txt header."""
    if not os.path.isfile(esp32_path):
        return None
    with open(esp32_path, 'r') as f:
        for line in f:
            m = re.search(r'Total parameters:\s*(\d+)', line)
            if m:
                return int(m.group(1))
    return None


def compute_metrics(model, X, Y, scaler, device='cpu'):
    """Compute MSE, MAE, RMSE, R2 in original (unscaled) space."""
    P, Yt, _ = get_predictions_unscaled(model, X, Y, scaler, device=device)
    mse = float(np.mean((P - Yt) ** 2))
    mae = float(np.mean(np.abs(P - Yt)))
    rmse = float(np.sqrt(mse))
    ss_res = np.sum((Yt - P) ** 2)
    ss_tot = np.sum((Yt - np.mean(Yt, axis=0)) ** 2)
    r2 = float(1 - (ss_res / ss_tot))
    return {'mse': mse, 'mae': mae, 'rmse': rmse, 'r2': r2}


def discover_seeds(config_dir):
    """Return sorted seed indices found under config_dir."""
    seeds = []
    if not os.path.isdir(config_dir):
        return seeds
    for name in os.listdir(config_dir):
        m = re.match(r'seed_(\d+)$', name)
        if m and os.path.isdir(os.path.join(config_dir, name)):
            seeds.append(int(m.group(1)))
    return sorted(seeds)


def read_loss_history(loss_path):
    """Load epoch/train_loss/val_loss from CSV."""
    rows = []
    with open(loss_path, newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({
                'epoch': int(row['epoch']),
                'train_loss': float(row['train_loss']),
                'val_loss': float(row['val_loss']),
            })
    return rows


def collect_seed_row(seed_dir, state, recompute=False, data_mesh=None, batch_size=64):
    """Gather metrics and file-size info for one seed."""
    pkl_path = os.path.join(seed_dir, 'model.pkl')
    esp32_path = os.path.join(seed_dir, 'model_esp32.txt')
    loss_path = os.path.join(seed_dir, 'loss_history.csv')

    if not os.path.isfile(pkl_path):
        return None

    with open(pkl_path, 'rb') as f:
        checkpoint = pickle.load(f)

    seed = int(checkpoint.get('seed', re.search(r'seed_(\d+)', seed_dir).group(1)))
    info = parse_config_info(seed_dir)
    n_params = info.get('parameters') or parse_esp32_params(esp32_path)

    row = {
        'seed': seed,
        'state': state,
        'n_params': n_params,
        'pkl_bytes': os.path.getsize(pkl_path),
        'esp32_bytes': os.path.getsize(esp32_path) if os.path.isfile(esp32_path) else 0,
        'val_loss': float(checkpoint.get('val_loss', np.nan)),
        'test_metrics': checkpoint.get('test_metrics', {}),
    }

    if os.path.isfile(loss_path):
        hist = read_loss_history(loss_path)
        row['train_loss_final'] = hist[-1]['train_loss']
        row['val_loss_final'] = hist[-1]['val_loss']
        row['n_epochs'] = len(hist)
        row['loss_history'] = hist
    else:
        row['train_loss_final'] = np.nan
        row['val_loss_final'] = np.nan
        row['n_epochs'] = 0
        row['loss_history'] = None

    row['metrics'] = {
        'test': dict(row['test_metrics']),
        'train': {},
        'val': {},
    }

    if recompute and data_mesh is not None:
        loaded = load_ann_model(pkl_path, device='cpu')
        res = prepare_data_for_training(
            data_mesh,
            output_type=state,
            batch_size=int(batch_size),
            seed=SPLIT_SEED,
            normalization='minmax',
            threshold=None,
            verbose=False,
        )
        train_X, train_Y = res[0].dataset.tensors
        vX, vY, tX, tY = res[3], res[4], res[5], res[6]
        scaler = loaded['scaler']
        model = loaded['model']
        row['metrics']['train'] = compute_metrics(model, train_X, train_Y, scaler)
        row['metrics']['val'] = compute_metrics(model, vX, vY, scaler)
        row['metrics']['test'] = compute_metrics(model, tX, tY, scaler)

    return row


def print_metrics_table(rows, state, config_id):
    """Print a text summary for one perturbation state."""
    if not rows:
        print(f"\n[{state}] No seed data found for config {config_id}")
        return

    print(f"\n{'=' * 78}")
    print(f"Config {config_id} — {STATE_LABELS.get(state, state)} ({state})")
    print(f"{'=' * 78}")
    print(f"{'Seed':>4}  {'Params':>7}  {'PKL [KB]':>9}  {'ESP32 [KB]':>10}  "
          f"{'Train loss':>11}  {'Val loss':>10}  {'Test R2':>9}  {'Test RMSE':>10}")
    print('-' * 78)

    for row in rows:
        test = row['metrics']['test']
        r2 = test.get('r2', np.nan)
        rmse = test.get('rmse', np.nan)
        print(f"{row['seed']:4d}  {row['n_params'] or '—':>7}  "
              f"{row['pkl_bytes'] / 1024:9.2f}  {row['esp32_bytes'] / 1024:10.2f}  "
              f"{row.get('train_loss_final', np.nan):11.6f}  "
              f"{row.get('val_loss_final', np.nan):10.6f}  "
              f"{r2:9.6f}  {rmse:10.6f}")

    test_r2 = [r['metrics']['test'].get('r2', np.nan) for r in rows]
    print(f"\nTest R2:  {np.nanmean(test_r2):.6f} +/- {np.nanstd(test_r2):.6f}  "
          f"(mean +/- 1σ over {len(rows)} seeds)")


def plot_training_curves(rows, save_path):
    """Overlay train/validation loss curves for all seeds."""
    fig, (ax_train, ax_val) = plt.subplots(1, 2, figsize=(12, 5))
    plotted = False

    for i, row in enumerate(rows):
        hist = row.get('loss_history')
        if not hist:
            continue
        c = PALETTE[i % len(PALETTE)]
        label = f"Seed {row['seed']}"
        epochs = [h['epoch'] for h in hist]
        ax_train.plot(epochs, [h['train_loss'] for h in hist], color=c, linewidth=1.6,
                      alpha=0.85, label=label)
        ax_val.plot(epochs, [h['val_loss'] for h in hist], color=c, linewidth=1.6,
                    alpha=0.85, label=label)
        plotted = True

    if not plotted:
        plt.close(fig)
        print(f"No loss history found; skipping {save_path}")
        return

    for ax, title, ylabel in [
        (ax_train, 'Training Loss', 'Train Loss'),
        (ax_val, 'Validation Loss', 'Val Loss'),
    ]:
        ax.set_xlabel('Epoch')
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight='bold')
        ax.set_yscale('log')
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper right', fontsize=10)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {save_path}")


def plot_metrics_bars(rows, save_path, recompute=False):
    """Bar chart of train/val/test metrics (mean +/- std over seeds)."""
    metrics = ['r2', 'rmse', 'mae', 'mse']
    splits = ['train', 'val', 'test'] if recompute else ['test']
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes = axes.ravel()

    for ax, metric in zip(axes, metrics):
        x = np.arange(len(splits))
        means, stds = [], []
        for split in splits:
            vals = [r['metrics'][split].get(metric, np.nan) for r in rows]
            vals = [v for v in vals if np.isfinite(v)]
            means.append(np.mean(vals) if vals else np.nan)
            stds.append(np.std(vals) if vals else np.nan)

        ax.bar(x, means, yerr=stds, capsize=4, color=PALETTE[:len(splits)],
               alpha=0.85, edgecolor='black', linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels([SPLIT_LABELS[s] for s in splits])
        ax.set_title(METRIC_LABELS[metric], fontweight='bold')
        ax.grid(True, axis='y', alpha=0.3)
        if metric == 'r2':
            ax.set_ylim(0, 1.05)

    title = 'Metrics (mean +/- 1σ over seeds)'
    if not recompute:
        title += ' — test split only (use --recompute-metrics for train/val)'
    fig.suptitle(title, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {save_path}")


def plot_model_sizes(rows, save_path):
    """Compare parameter count and on-disk file sizes."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    labels = [f"S{row['seed']}" for row in rows]

    params = [row['n_params'] or 0 for row in rows]
    pkl_kb = [row['pkl_bytes'] / 1024 for row in rows]
    esp32_kb = [row['esp32_bytes'] / 1024 for row in rows]

    for ax, values, title, ylabel in [
        (axes[0], params, 'Trainable Parameters', 'Count'),
        (axes[1], pkl_kb, 'Full Model (model.pkl)', 'Size [KB]'),
        (axes[2], esp32_kb, 'ESP32 Export (model_esp32.txt)', 'Size [KB]'),
    ]:
        ax.bar(labels, values, color=PALETTE[0], alpha=0.85, edgecolor='black', linewidth=0.5)
        ax.set_title(title, fontweight='bold')
        ax.set_ylabel(ylabel)
        ax.grid(True, axis='y', alpha=0.3)

    if params and len(set(params)) == 1:
        axes[0].set_ylim(0, params[0] * 1.15)

    fig.suptitle('Model Size per Seed', fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {save_path}")


def plot_test_r2_by_seed(all_rows, config_id, save_path):
    """Cross-state comparison of test R² for each seed."""
    fig, ax = plt.subplots(figsize=(10, 5))
    width = 0.18
    x = np.arange(len(SEEDS))

    for i, state in enumerate(STATES):
        state_rows = {r['seed']: r for r in all_rows if r['state'] == state}
        r2_vals = [state_rows.get(s, {}).get('metrics', {}).get('test', {}).get('r2', np.nan)
                   for s in SEEDS]
        offset = (i - 1.5) * width
        ax.bar(x + offset, r2_vals, width=width, label=STATE_LABELS[state],
               color=PALETTE[i], alpha=0.85, edgecolor='black', linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels([f'Seed {s}' for s in SEEDS])
    ax.set_ylabel(r'Test $R^2$')
    ax.set_title(f'Config {config_id} — Test $R^2$ by Perturbation and Seed', fontweight='bold')
    ax.set_ylim(0, 1.05)
    ax.legend(loc='lower right', ncol=2)
    ax.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {save_path}")


def export_metrics_csv(all_rows, save_path, recompute=False):
    """Write long-format CSV with all collected metrics."""
    splits = ['train', 'val', 'test'] if recompute else ['test']
    fieldnames = [
        'state', 'seed', 'split', 'n_params', 'pkl_kb', 'esp32_kb',
        'train_loss_final', 'val_loss_final', 'val_loss_checkpoint', 'n_epochs',
        'mse', 'mae', 'rmse', 'r2',
    ]
    records = []
    for row in all_rows:
        base = {
            'seed': row['seed'],
            'n_params': row['n_params'],
            'pkl_kb': row['pkl_bytes'] / 1024,
            'esp32_kb': row['esp32_bytes'] / 1024,
            'train_loss_final': row.get('train_loss_final'),
            'val_loss_final': row.get('val_loss_final'),
            'val_loss_checkpoint': row.get('val_loss'),
            'n_epochs': row.get('n_epochs'),
        }
        for split in splits:
            rec = {'state': row['state'], 'split': split, **base}
            for metric in ('mse', 'mae', 'rmse', 'r2'):
                rec[metric] = row['metrics'][split].get(metric, '')
            records.append(rec)

    with open(save_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
    print(f"Saved: {save_path}")


def process_state(state, dataset, config_id, recompute=False, data_mesh=None, batch_size=64):
    """Load all seeds for one state and generate per-state plots."""
    config_dir = os.path.join(OPT_BASE, dataset, state, f'config_{config_id}')
    if not os.path.isdir(config_dir):
        print(f"Directory not found: {config_dir}")
        return []

    seeds = discover_seeds(config_dir) or SEEDS
    first_seed_dir = os.path.join(config_dir, f'seed_{seeds[0]}')
    info = parse_config_info(first_seed_dir)
    batch_size = int(info.get('batch', batch_size))

    rows = []
    for seed in seeds:
        seed_dir = os.path.join(config_dir, f'seed_{seed}')
        row = collect_seed_row(
            seed_dir, state, recompute=recompute,
            data_mesh=data_mesh, batch_size=batch_size,
        )
        if row is not None:
            rows.append(row)

    if not rows:
        print(f"No seed results in {config_dir}")
        return []

    print_metrics_table(rows, state, config_id)
    plot_training_curves(rows, os.path.join(config_dir, 'config_training_curves.png'))
    plot_metrics_bars(rows, os.path.join(config_dir, 'config_metrics_bars.png'), recompute=recompute)
    plot_model_sizes(rows, os.path.join(config_dir, 'config_model_sizes.png'))
    return rows


def main():
    parser = argparse.ArgumentParser(description='Plot ANN optimization results for one config')
    parser.add_argument('--config', required=True,
                        help='Configuration ID (e.g. 7, 20)')
    parser.add_argument('--data', default=NEW_DATA,
                        help=f'Dataset folder name (default: {NEW_DATA})')
    parser.add_argument('--recompute-metrics', action='store_true',
                        help='Reload training data and recompute train/val/test metrics')
    parser.add_argument('--show', action='store_true',
                        help='Display plots interactively after saving')
    args = parser.parse_args()

    config_id = str(args.config).replace('config_', '')
    dataset_dir = os.path.join(OPT_BASE, args.data)
    if not os.path.isdir(dataset_dir):
        print(f"Dataset directory not found: {dataset_dir}")
        raise SystemExit(1)

    data_mesh = None
    if args.recompute_metrics:
        data_path = resolve_data_path(args.data)
        if data_path is None:
            print(f"WARNING: training data not found for '{args.data}'; "
                  f"skipping metric recompute (test metrics from checkpoints only)")
            args.recompute_metrics = False
        else:
            print(f"Loading training data: {data_path}")
            with open(data_path, 'rb') as f:
                data_mesh = pickle.load(f)

    summary_dir = os.path.join(dataset_dir, f'config_{config_id}_plots')
    os.makedirs(summary_dir, exist_ok=True)

    all_rows = []
    for state in STATES:
        rows = process_state(
            state, args.data, config_id,
            recompute=args.recompute_metrics,
            data_mesh=data_mesh,
        )
        all_rows.extend(rows)

    if not all_rows:
        print(f"No results found for config {config_id} under {dataset_dir}")
        raise SystemExit(1)

    plot_test_r2_by_seed(all_rows, config_id,
                       os.path.join(summary_dir, 'test_r2_all_states.png'))
    export_metrics_csv(all_rows, os.path.join(summary_dir, 'metrics_all_states.csv'),
                       recompute=args.recompute_metrics)

    print(f"\nSummary plots saved to: {summary_dir}")
    if args.show:
        plt.show()


if __name__ == '__main__':
    main()

# -*- coding: utf-8 -*-
"""
Optimal ANN Hyperparameter Search with PARALLEL EXECUTION
Created by: O Break
Version: 4.0 - Multi-state loop, per-seed saving, seed statistics

Loops over the four perturbation states (drag_f, drag_t, srp_f, srp_t).
The data split is fixed (SPLIT_SEED); only the network initialization and
batch order vary across SEEDS, isolating training stochasticity.
"""

import os
import time
import pickle
import random
import argparse
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from multiprocessing import Pool, cpu_count

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib as mpl
from tqdm import tqdm

from core.ann_tools import (
    prepare_data_for_training,
    MLP,
    run_train_batch,
    get_predictions_unscaled,
    load_ann_model,
)

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times"],
    "font.size": 18,
    "axes.titlesize": 18,
    "axes.labelsize": 18,
    "xtick.labelsize": 18,
    "ytick.labelsize": 18,
    "legend.fontsize": 16,
    "figure.titlesize": 18,
    "mathtext.fontset": "stix",
    "mathtext.rm": "Times New Roman",
})

# ==========================
# CONFIGURATION
# ==========================

DEFAULT_DATASET = "cubesat_6u_deploy_data_500_sample_50000"
DEFAULT_EPOCHS = 1000


def _parse_cli():
    """Parse CLI args at import time, before the global data load.

    parse_known_args is used so that multiprocessing worker re-imports
    (or any extra flags) do not crash argument parsing.
    """
    p = argparse.ArgumentParser(
        description="Optimal ANN hyperparameter search with parallel execution"
    )
    p.add_argument(
        "--data", "-d", default=DEFAULT_DATASET,
        help="Dataset name (stem) or path. A bare name is resolved under "
             "./results/data/ (default: %(default)s)"
    )
    p.add_argument(
        "--epochs", "-e", type=int, default=DEFAULT_EPOCHS,
        help=f"Number of training epochs (default: {DEFAULT_EPOCHS})"
    )
    args, _ = p.parse_known_args()
    return args


_CLI = _parse_cli()

MAIN_FOLDER = "./results/data/"
# Accept either a bare dataset name or an explicit (relative/absolute) path
_data_arg = _CLI.data
if os.sep in _data_arg or _data_arg.startswith("."):
    DATA_PATH = _data_arg
else:
    DATA_PATH = MAIN_FOLDER + _data_arg

BASE_NAME_FILE = Path(DATA_PATH).stem

# States to train, one full search each
STATES = ['drag_f', 'drag_t']#, 'srp_f', 'srp_t']

# Threshold for filtering near-zero values
THRESHOLD_VALUE = None

# ==========================
# HYPERPARAMETER GRID
# ==========================

LAYERS_LIST = [4, 6, 8]
HIDDEN_LIST = [4, 8, 12, 16, 24]
ACT_LIST = ["tanh"]
LR_LIST = [1e-2, 1e-3]
BATCH_LIST = [64, 128]

# Seeds vary initialization only; split is fixed
SPLIT_SEED = 42
SEEDS = [0, 1, 2, 3, 4]

# Training parameters
EPOCHS = _CLI.epochs
PATIENCE = int(min(100, EPOCHS * 0.1))
WEIGHT_DECAY = 1e-4

# Parallelization settings
N_WORKERS = 5#int(os.environ.get("SLURM_CPUS_PER_TASK", max(1, cpu_count() - 4)))

# Device
DEVICE = torch.device("cpu") # "cuda" if torch.cuda.is_available() else

# ==========================
# LOAD DATA (GLOBAL, constant across states)
# ==========================

print("Loading data...")
with open(DATA_PATH, "rb") as file_:
    data_mesh = pickle.load(file_)
print("Keys:", list(data_mesh.keys()))


# ==========================
# HELPER FUNCTIONS
# ==========================

def count_params(model):
    """Count total trainable parameters in model"""
    return sum(p.numel() for p in model.parameters())


def save_config_info(config_dir, config_dict, config_id):
    """Save configuration information to text file"""
    info_path = os.path.join(config_dir, "config_info.txt")
    with open(info_path, 'w') as f:
        f.write("=" * 70 + "\n")
        f.write(f"CONFIGURATION {config_id}\n")
        f.write("=" * 70 + "\n\n")
        f.write("Hyperparameters:\n")
        f.write("-" * 70 + "\n")
        for key, value in config_dict.items():
            f.write(f"{key:20s}: {value}\n")
        f.write("\n")
    return info_path


def export_model_for_esp32(model, scaler, filename, config, state):
    """Export model to ESP32 C array format"""
    in_dim = model.net[0].in_features
    out_dim = model.net[-1].out_features
    hidden = config['hidden']
    layers = config['layers']
    activation = config['activation']
    total_params = sum(p.numel() for p in model.parameters())

    with open(filename, 'w') as f:
        f.write(f"// ANN Model for {state}\n")
        f.write(f"// Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("//" + "=" * 60 + "\n\n")

        f.write("// MODEL ARCHITECTURE\n")
        f.write(f"// Input dimension: {in_dim}\n")
        f.write(f"// Output dimension: {out_dim}\n")
        f.write(f"// Hidden layers: {layers}\n")
        f.write(f"// Neurons per hidden layer: {hidden}\n")
        f.write(f"// Activation function: {activation}\n")
        f.write(f"// Total parameters: {total_params}\n\n")

        layer_idx = 0
        for name, param in model.named_parameters():
            if 'weight' in name:
                weights = param.data.cpu().numpy()
                rows, cols = weights.shape
                f.write(f"// Layer {layer_idx}: {name}\n")
                f.write(f"// Shape: ({rows}, {cols})\n")
                f.write(f"float W{layer_idx}[{rows}][{cols}] = {{\n")
                for i in range(rows):
                    f.write("  {")
                    f.write(", ".join([f"{weights[i, j]:.8f}" for j in range(cols)]))
                    f.write("}")
                    if i < rows - 1:
                        f.write(",")
                    f.write("\n")
                f.write("};\n\n")
            elif 'bias' in name:
                biases = param.data.cpu().numpy()
                size = len(biases)
                f.write(f"// Layer {layer_idx}: {name}\n")
                f.write(f"// Shape: ({size},)\n")
                f.write(f"float B{layer_idx}[{size}] = {{\n")
                f.write("  ")
                f.write(", ".join([f"{b:.8f}" for b in biases]))
                f.write("\n};\n\n")
                layer_idx += 1

        f.write("\n// NORMALIZATION PARAMETERS\n")
        if hasattr(scaler, 'data_min_'):
            f.write("// Scaler type: MinMaxScaler\n\n")
            f.write(f"float output_data_min[{out_dim}] = {{")
            f.write(", ".join([f"{x:.8f}" for x in scaler.data_min_]))
            f.write("};\n\n")
            f.write(f"float output_data_max[{out_dim}] = {{")
            f.write(", ".join([f"{x:.8f}" for x in scaler.data_max_]))
            f.write("};\n\n")
            f.write(f"float output_scale[{out_dim}] = {{")
            f.write(", ".join([f"{x:.8f}" for x in scaler.scale_]))
            f.write("};\n\n")
            f.write(f"float output_min[{out_dim}] = {{")
            f.write(", ".join([f"{x:.8f}" for x in scaler.min_]))
            f.write("};\n\n")
        f.write("// Usage: Implement forward pass with these weights\n")


def save_training_curves(train_losses, val_losses, save_path):
    """Save training curves plot for a single run"""
    plt.figure(figsize=(8, 6))
    plt.plot(train_losses, label='Training Loss', linewidth=2, alpha=0.8)
    plt.plot(val_losses, label='Validation Loss', linewidth=2, alpha=0.8)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Progress', fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.yscale('log')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def compute_metrics(model, X, Y, scaler):
    """Compute MSE, MAE, RMSE, R2 in original (unscaled) space"""
    P, Yt, _ = get_predictions_unscaled(model, X, Y, scaler, device=DEVICE)
    mse = float(np.mean((P - Yt) ** 2))
    mae = float(np.mean(np.abs(P - Yt)))
    rmse = float(np.sqrt(mse))
    ss_res = np.sum((Yt - P) ** 2)
    ss_tot = np.sum((Yt - np.mean(Yt, axis=0)) ** 2)
    r2 = float(1 - (ss_res / ss_tot))
    return {'mse': mse, 'mae': mae, 'rmse': rmse, 'r2': r2}


def evaluate_and_save_predictions(model, tX, tY, scaler, config_dir, model_type, dataset_name='predictions'):
    """Evaluate model and save prediction plots with R² score"""

    model.eval()

    P_test, Y_test, X_test = get_predictions_unscaled(
        model, tX, tY, scaler, normalization='minmax', device=DEVICE
    )

    if 'f' in model_type:
        output_names = ['Fx', 'Fy', 'Fz']
    elif 't' in model_type:
        output_names = ['Tx', 'Ty', 'Tz']
    else:
        output_names = [f'Output_{i}' for i in range(P_test.shape[1])]

    ss_res = np.sum((Y_test - P_test) ** 2)
    ss_tot = np.sum((Y_test - np.mean(Y_test, axis=0)) ** 2)
    r2_score = 1 - (ss_res / ss_tot)

    n_outputs = P_test.shape[1]
    fig, axes = plt.subplots(1, n_outputs, figsize=(5 * n_outputs, 4))

    if n_outputs == 1:
        axes = [axes]

    for i, (ax, name) in enumerate(zip(axes, output_names)):
        ax.scatter(Y_test[:, i], P_test[:, i], alpha=0.5, s=20)

        min_val = min(Y_test[:, i].min(), P_test[:, i].min())
        max_val = max(Y_test[:, i].max(), P_test[:, i].max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect')

        ss_res_i = np.sum((Y_test[:, i] - P_test[:, i]) ** 2)
        ss_tot_i = np.sum((Y_test[:, i] - np.mean(Y_test[:, i])) ** 2)
        r2_i = 1 - (ss_res_i / ss_tot_i)

        ax.set_xlabel(f'True {name}')
        ax.set_ylabel(f'Predicted {name}')
        ax.set_title(f'{name} (R²={r2_i:.4f})', fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()

    dataset_title_map = {
        'train_predictions': 'Training Dataset',
        'val_predictions': 'Validation Dataset',
        'test_predictions': 'Test Dataset',
        'best_config_test_predictions': 'Best Config - Test Dataset',
        'predictions': 'Predictions'
    }
    main_title = dataset_title_map.get(dataset_name, dataset_name.replace('_', ' ').title())
    fig.suptitle(main_title, fontweight='bold', y=1.02)

    plot_path = os.path.join(config_dir, f'{dataset_name}.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()

    mse = np.mean((P_test - Y_test) ** 2)
    mae = np.mean(np.abs(P_test - Y_test))
    rmse = np.sqrt(mse)

    per_output_metrics = []
    for i in range(n_outputs):
        mse_i = np.mean((P_test[:, i] - Y_test[:, i]) ** 2)
        mae_i = np.mean(np.abs(P_test[:, i] - Y_test[:, i]))
        rmse_i = np.sqrt(mse_i)

        ss_res_i = np.sum((Y_test[:, i] - P_test[:, i]) ** 2)
        ss_tot_i = np.sum((Y_test[:, i] - np.mean(Y_test[:, i])) ** 2)
        r2_i = 1 - (ss_res_i / ss_tot_i)

        per_output_metrics.append({
            'output': output_names[i],
            'mse': float(mse_i),
            'mae': float(mae_i),
            'rmse': float(rmse_i),
            'r2': float(r2_i)
        })

    return {
        'overall': {'mse': float(mse), 'mae': float(mae), 'rmse': float(rmse), 'r2': float(r2_score)},
        'per_output': per_output_metrics
    }


def train_single_config(config_dict, output_type, seed, epochs):
    """Train a single configuration with a given seed (fixed split)"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    patience = int(min(50, epochs * 0.1))

    # Split is fixed via SPLIT_SEED; only init/shuffle vary with `seed`
    res_data = prepare_data_for_training(
        data_mesh,
        output_type=output_type,
        batch_size=config_dict['batch'],
        seed=SPLIT_SEED,
        normalization='minmax',
        threshold=THRESHOLD_VALUE,
        verbose=False,
    )
    train_loader, val_loader, test_loader, vX, vY, tX, tY, scaler, col_out = res_data

    in_dim = len(train_loader.dataset.tensors[0][0])
    out_dim = len(train_loader.dataset.tensors[1][0])

    model = MLP(
        in_dim=in_dim,
        out_dim=out_dim,
        hidden=config_dict['hidden'],
        layers=config_dict['layers'],
        activation=config_dict['activation']
    )

    model, val_loss, train_losses, val_losses = run_train_batch(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=epochs,
        lr=config_dict['lr'],
        weight_decay=WEIGHT_DECAY,
        patience=patience,
        device=DEVICE
    )

    train_X = train_loader.dataset.tensors[0]
    train_Y = train_loader.dataset.tensors[1]

    return model, val_loss, train_losses, val_losses, train_X, train_Y, vX, vY, tX, tY, scaler


# ==========================
# PARALLEL WORKER
# ==========================

def process_single_configuration(args):
    """
    Process one configuration across all seeds.
    State and out_dir travel in args (robust under spawn/Windows).
    Saves the best model of EACH seed; aggregates test metrics over seeds.
    """
    config_id, act, layers, hidden, lr, batch, params, state, out_dir, epochs = args

    try:
        config_dict = {
            'activation': act,
            'layers': layers,
            'hidden': hidden,
            'lr': lr,
            'batch': batch,
            'parameters': params
        }

        seed_val_losses = []
        seed_test_r2 = []
        seed_test_rmse = []
        seed_test_mae = []

        for seed in SEEDS:
            (model, val_loss, train_losses, val_losses,
             train_X, train_Y, vX, vY, tX, tY, scaler) = \
                train_single_config(config_dict, state, seed, epochs)

            # Per-seed output folder
            seed_dir = os.path.join(out_dir, f"config_{config_id}", f"seed_{seed}")
            os.makedirs(seed_dir, exist_ok=True)

            save_config_info(seed_dir, config_dict, config_id)

            # Test metrics for this seed (best weights already loaded by run_train_batch)
            test_metrics = compute_metrics(model, tX, tY, scaler)
            seed_val_losses.append(float(val_loss))
            seed_test_r2.append(test_metrics['r2'])
            seed_test_rmse.append(test_metrics['rmse'])
            seed_test_mae.append(test_metrics['mae'])

            # Save the best model of this seed
            checkpoint = {
                'model_state_dict': model.state_dict(),
                'model_architecture': config_dict,
                'scaler': scaler,
                'test_metrics': test_metrics,
                'val_loss': float(val_loss),
                'seed': seed,
                'state': state,
                'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
            }
            with open(os.path.join(seed_dir, 'model.pkl'), 'wb') as f:
                pickle.dump(checkpoint, f)

            export_model_for_esp32(
                model, scaler, os.path.join(seed_dir, 'model_esp32.txt'),
                config_dict, state
            )

            save_training_curves(
                train_losses, val_losses,
                os.path.join(seed_dir, 'training_curves.png')
            )

            evaluate_and_save_predictions(
                model, train_X, train_Y, scaler,
                seed_dir, state, dataset_name='train_predictions'
            )
            evaluate_and_save_predictions(
                model, vX, vY, scaler,
                seed_dir, state, dataset_name='val_predictions'
            )
            evaluate_and_save_predictions(
                model, tX, tY, scaler,
                seed_dir, state, dataset_name='test_predictions'
            )

            # Loss history for later overlay plots
            n_ep = len(train_losses)
            pd.DataFrame({
                'epoch': np.arange(1, n_ep + 1),
                'train_loss': train_losses,
                'val_loss': val_losses
            }).to_csv(os.path.join(seed_dir, 'loss_history.csv'), index=False)

        best_seed_idx = int(np.argmin(seed_val_losses))

        result_summary = {
            'config_id': config_id,
            'activation': act,
            'layers': layers,
            'hidden': hidden,
            'lr': lr,
            'batch': batch,
            'parameters': params,
            'val_loss_mean': float(np.mean(seed_val_losses)),
            'val_loss_std': float(np.std(seed_val_losses)),
            'test_r2_mean': float(np.mean(seed_test_r2)),
            'test_r2_std': float(np.std(seed_test_r2)),
            'test_rmse_mean': float(np.mean(seed_test_rmse)),
            'test_rmse_std': float(np.std(seed_test_rmse)),
            'test_mae_mean': float(np.mean(seed_test_mae)),
            'test_mae_std': float(np.std(seed_test_mae)),
            'best_seed': SEEDS[best_seed_idx],
            # Raw per-seed lists (used for stats / boxplots, dropped before CSV)
            'seed_val_losses': seed_val_losses,
            'seed_test_r2': seed_test_r2,
            'seed_test_rmse': seed_test_rmse,
            'seed_test_mae': seed_test_mae,
        }
        return result_summary

    except Exception as e:
        print(f"ERROR in Config {config_id} ({state}): {str(e)}")
        import traceback
        traceback.print_exc()
        return None


def run_comprehensive_search_parallel(state, out_dir, epochs):
    """Run the hyperparameter search for one state, in parallel"""
    print("\n" + "=" * 70)
    print(f"PARALLEL HYPERPARAMETER SEARCH - {state}")
    print(f"Output: {out_dir} | Workers: {N_WORKERS} | Epochs: {epochs}")
    print("=" * 70)

    configs_to_run = []
    config_id = 1
    for act in ACT_LIST:
        for layers in LAYERS_LIST:
            for hidden in HIDDEN_LIST:
                for lr in LR_LIST:
                    for batch in BATCH_LIST:
                        in_dim, out_dim = 3, 3
                        params = (in_dim * hidden + hidden) + \
                                 max(0, layers - 1) * (hidden * hidden + hidden) + \
                                 (hidden * out_dim + out_dim)
                        configs_to_run.append(
                            (config_id, act, layers, hidden, lr, batch, params, state, out_dir, epochs)
                        )
                        config_id += 1

    total_configs = len(configs_to_run)
    print(f"Configs: {total_configs} | Seeds each: {len(SEEDS)} | "
          f"Total runs: {total_configs * len(SEEDS)}")

    with Pool(processes=N_WORKERS) as pool:
        results = list(tqdm(
            pool.imap(process_single_configuration, configs_to_run),
            total=total_configs, desc=f"Training {state}", unit="config"
        ))

    all_results = [r for r in results if r is not None]
    if len(all_results) < total_configs:
        print(f"WARNING: {total_configs - len(all_results)} configurations failed")

    results_df = pd.DataFrame(all_results)
    create_comparison_plots(results_df, out_dir)

    return results_df


def create_comparison_plots(results_df, out_dir):
    """Create comprehensive comparison plots (UNCHANGED FROM ORIGINAL)"""

    print("\n" + "=" * 70)
    print("CREATING COMPARISON PLOTS")
    print("=" * 70)

    # 1. Config ID vs Loss
    plt.figure(figsize=(8, 6))
    x = results_df['config_id'].values
    y_mean = results_df['val_loss_mean'].values
    y_std = results_df['val_loss_std'].values

    plt.errorbar(x, y_mean, yerr=y_std, fmt='o', capsize=3, alpha=0.7,
                 markersize=5, linewidth=1)

    best_idx = y_mean.argmin()
    best_config_id = x[best_idx]
    plt.scatter([best_config_id], [y_mean[best_idx]],
                color='red', s=200, marker='*', zorder=5,
                label=f'Best (Config {best_config_id})')

    plt.xlabel('Configuration ID')
    plt.ylabel('Validation Loss (mean ± std)')
    plt.title('Configuration Performance Comparison', fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plot1_path = os.path.join(out_dir, 'all_configs_comparison.png')
    plt.savefig(plot1_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {plot1_path}")

    # 2. N_layers vs Loss
    plt.figure(figsize=(8, 6))

    for act in results_df['activation'].unique():
        subset = results_df[results_df['activation'] == act]
        grouped = subset.groupby('layers')['val_loss_mean'].agg(['mean', 'std'])
        plt.errorbar(grouped.index, grouped['mean'], yerr=grouped['std'],
                     marker='o', label=act, capsize=5, markersize=8, linewidth=2)

    plt.xlabel('Number of Layers')
    plt.ylabel('Validation Loss (mean ± std)')
    plt.title('Network Depth vs Performance', fontweight='bold')
    plt.legend(title='Activation')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plot2_path = os.path.join(out_dir, 'layers_vs_loss.png')
    plt.savefig(plot2_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {plot2_path}")

    # 3. N_neurons vs Loss
    plt.figure(figsize=(8, 6))

    for act in results_df['activation'].unique():
        subset = results_df[results_df['activation'] == act]
        grouped = subset.groupby('hidden')['val_loss_mean'].agg(['mean', 'std'])
        plt.errorbar(grouped.index, grouped['mean'], yerr=grouped['std'],
                     marker='s', label=act, capsize=5, markersize=8, linewidth=2)

    plt.xlabel('Number of Neurons per Layer')
    plt.ylabel('Validation Loss (mean ± std)')
    plt.title('Network Width vs Performance', fontweight='bold')
    plt.legend(title='Activation')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plot3_path = os.path.join(out_dir, 'neurons_vs_loss.png')
    plt.savefig(plot3_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {plot3_path}")

    # 4. Parameters vs Loss (Pareto plot)
    plt.figure(figsize=(8, 6))

    for act in results_df['activation'].unique():
        subset = results_df[results_df['activation'] == act]
        plt.scatter(subset['parameters'], subset['val_loss_mean'],
                    alpha=0.7, s=80, label=act)

    plt.xlabel('Number of Parameters')
    plt.ylabel('Validation Loss')
    plt.title('Model Complexity vs Performance', fontweight='bold')
    plt.legend(title='Activation')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plot4_path = os.path.join(out_dir, 'parameters_vs_loss.png')
    plt.savefig(plot4_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {plot4_path}")

    # 5. Learning rate effect
    plt.figure(figsize=(8, 6))

    for act in results_df['activation'].unique():
        subset = results_df[results_df['activation'] == act]
        grouped = subset.groupby('lr')['val_loss_mean'].agg(['mean', 'std'])
        plt.errorbar(grouped.index, grouped['mean'], yerr=grouped['std'],
                     marker='D', label=act, capsize=5, markersize=8, linewidth=2)

    plt.xlabel('Learning Rate')
    plt.ylabel('Validation Loss (mean ± std)')
    plt.title('Learning Rate vs Performance', fontweight='bold')
    plt.xscale('log')
    plt.legend(title='Activation')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plot5_path = os.path.join(out_dir, 'lr_vs_loss.png')
    plt.savefig(plot5_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {plot5_path}")

    print("=" * 70)


# ==========================
# STATE-LEVEL POST-PROCESSING
# ==========================

def plot_parameters_vs_loss(results_df, out_dir, best_id):
    """Parameters vs validation loss, showing all seeds"""
    plt.figure(figsize=(8, 6))
    for _, row in results_df.iterrows():
        p = row['parameters']
        for v in row['seed_val_losses']:
            plt.scatter(p, v, color='steelblue', alpha=0.25, s=18)
    plt.scatter(results_df['parameters'], results_df['val_loss_mean'],
                color='black', s=40, marker='o', label='Seed mean')
    best = results_df[results_df['config_id'] == best_id].iloc[0]
    plt.scatter([best['parameters']], [best['val_loss_mean']],
                color='red', s=220, marker='*', zorder=5,
                label=f"Best (config {best_id})")
    plt.xlabel('Number of Parameters')
    plt.ylabel('Validation Loss')
    plt.title('Model Complexity vs Performance', fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'parameters_vs_loss.png'),
                dpi=300, bbox_inches='tight')
    plt.close()


def plot_best_config_curves(out_dir, best_id):
    """Overlay validation curves of the 5 seeds for the best config"""
    plt.figure(figsize=(8, 6))
    for seed in SEEDS:
        path = os.path.join(out_dir, f"config_{best_id}", f"seed_{seed}", 'loss_history.csv')
        if not os.path.exists(path):
            continue
        h = pd.read_csv(path)
        plt.plot(h['epoch'], h['val_loss'], linewidth=1.8, alpha=0.85,
                 label=f'Seed {seed}')
    plt.xlabel('Epoch')
    plt.ylabel('Validation Loss')
    plt.title(f'Best Config {best_id} - Seed Curves', fontweight='bold')
    plt.yscale('log')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'best_config_training_curves.png'),
                dpi=300, bbox_inches='tight')
    plt.close()


def plot_best_config_boxplot(best_row, out_dir):
    """Boxplot of test R2 and RMSE across seeds for the best config"""
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].boxplot(best_row['seed_test_r2'], tick_labels=['R2'])
    axes[0].scatter(np.ones(len(best_row['seed_test_r2'])),
                    best_row['seed_test_r2'], color='red', alpha=0.6, zorder=3)
    axes[0].set_title('Test R2', fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    axes[1].boxplot(best_row['seed_test_rmse'], tick_labels=['RMSE'])
    axes[1].scatter(np.ones(len(best_row['seed_test_rmse'])),
                    best_row['seed_test_rmse'], color='red', alpha=0.6, zorder=3)
    axes[1].set_title('Test RMSE', fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'best_config_seed_boxplot.png'),
                dpi=300, bbox_inches='tight')
    plt.close()


def process_state_results(results_df, state, out_dir):
    """Save CSVs, pick best config, generate paper figures for one state"""
    if results_df.empty:
        print(f"No results for {state}, skipping post-processing.")
        return

    list_cols = ['seed_val_losses', 'seed_test_r2', 'seed_test_rmse', 'seed_test_mae']

    # Per-seed long table (all configs)
    rows = []
    for _, r in results_df.iterrows():
        for i, seed in enumerate(SEEDS):
            rows.append({
                'config_id': r['config_id'],
                'seed': seed,
                'val_loss': r['seed_val_losses'][i],
                'test_r2': r['seed_test_r2'][i],
                'test_rmse': r['seed_test_rmse'][i],
                'test_mae': r['seed_test_mae'][i],
            })
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, 'all_seed_metrics.csv'), index=False)

    # Aggregated table (drop list cols for a clean CSV)
    agg_df = results_df.drop(columns=list_cols)
    agg_df.to_csv(os.path.join(out_dir, 'all_results.csv'), index=False)

    # Best config by mean validation loss
    best_idx = results_df['val_loss_mean'].idxmin()
    best = results_df.loc[best_idx]
    best_id = int(best['config_id'])
    best_seed = int(best['best_seed'])

    # Figures
    plot_parameters_vs_loss(results_df, out_dir, best_id)
    plot_best_config_curves(out_dir, best_id)
    plot_best_config_boxplot(best, out_dir)

    # Test prediction scatter for best config / best seed
    model_path = os.path.join(out_dir, f"config_{best_id}", f"seed_{best_seed}", 'model.pkl')
    loaded = load_ann_model(model_path, device=str(DEVICE))
    res_data = prepare_data_for_training(
        data_mesh, output_type=state, batch_size=int(best['batch']),
        seed=SPLIT_SEED, normalization='minmax', threshold=THRESHOLD_VALUE,
        verbose=False,
    )
    tX, tY = res_data[5], res_data[6]
    evaluate_and_save_predictions(
        loaded['model'], tX, tY, loaded['scaler'],
        out_dir, state, dataset_name='best_config_test_predictions'
    )

    # Best config summary
    with open(os.path.join(out_dir, "BEST_CONFIG_INFO.txt"), 'w') as f:
        f.write("=" * 70 + "\n")
        f.write(f"BEST CONFIGURATION - {state}\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Config ID: {best_id}\n")
        f.write(f"Best seed: {best_seed}\n")
        f.write(f"Model: config_{best_id}/seed_{best_seed}/model.pkl\n\n")
        f.write("Hyperparameters:\n")
        f.write(f"  Activation: {best['activation']}\n")
        f.write(f"  Layers: {int(best['layers'])}\n")
        f.write(f"  Hidden neurons: {int(best['hidden'])}\n")
        f.write(f"  Learning rate: {best['lr']}\n")
        f.write(f"  Batch size: {int(best['batch'])}\n")
        f.write(f"  Parameters: {int(best['parameters'])}\n\n")
        f.write("Across seeds (mean +/- std):\n")
        f.write(f"  Val loss:  {best['val_loss_mean']:.6f} +/- {best['val_loss_std']:.6f}\n")
        f.write(f"  Test R2:   {best['test_r2_mean']:.6f} +/- {best['test_r2_std']:.6f}\n")
        f.write(f"  Test RMSE: {best['test_rmse_mean']:.6f} +/- {best['test_rmse_std']:.6f}\n")
        f.write(f"  Test MAE:  {best['test_mae_mean']:.6f} +/- {best['test_mae_std']:.6f}\n\n")
        f.write("Per-seed test metrics:\n")
        for i, seed in enumerate(SEEDS):
            f.write(f"  Seed {seed}: R2={best['seed_test_r2'][i]:.6f}  "
                    f"RMSE={best['seed_test_rmse'][i]:.6f}  "
                    f"MAE={best['seed_test_mae'][i]:.6f}\n")

    print(f"\n[{state}] Best config {best_id} (seed {best_seed}): "
          f"R2 {best['test_r2_mean']:.4f} +/- {best['test_r2_std']:.4f}")


# ==========================
# MAIN EXECUTION
# ==========================

if __name__ == "__main__":
    epochs = _CLI.epochs

    start_time = time.time()
    print(f"Available CPUs: {cpu_count()}, Using: {N_WORKERS} workers")
    print(f"Using device: {DEVICE}")
    print(f"Data: {BASE_NAME_FILE}")
    print(f"States: {STATES}")
    print(f"Epochs: {epochs}")

    for state in STATES:
        out_dir = f"./results/optimization/{BASE_NAME_FILE}/{state}"
        os.makedirs(out_dir, exist_ok=True)

        print("\n" + "#" * 70)
        print(f"# STATE: {state}")
        print("#" * 70)

        results_df = run_comprehensive_search_parallel(state, out_dir, epochs)
        process_state_results(results_df, state, out_dir)

    elapsed = time.time() - start_time
    print("\n" + "=" * 70)
    print(f"ALL STATES COMPLETED in {elapsed / 60:.2f} minutes")
    print("=" * 70)
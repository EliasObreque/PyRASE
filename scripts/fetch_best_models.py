#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fetch best-config results from Higgs (run in WSL).

For every experiment under results/optimization/<dataset>/<state>/ it:
  1. Downloads the global / comparison files of every state
     (all_results.csv, all_seed_metrics.csv, BEST_CONFIG_INFO.txt and
     summary .png plots).
  2. Prints, per state, the best config of EACH seed and the average winner.
  3. Runs Pareto analysis: identifies the knee-point config (smallest model
     with diminishing-returns accuracy) for each state.
  4. Downloads BOTH the average winner AND the knee config for ALL seeds.

Content-driven: re-run after retraining and it adapts to new winners.
Incremental: rsync only transfers what changed.

Usage:
    python fetch_best_models.py
    python fetch_best_models.py cubesat_6u_deploy_data_500_sample_50000
    python fetch_best_models.py all
"""

import os
import re
import csv
import glob
import math
import argparse
import subprocess
from collections import defaultdict

# ==========================
# CONFIGURATION (edit if paths change)
# ==========================

SSH_HOST = "mndc5@higgs"
REMOTE_PATH = "/hpcfs/home/mndc5/ml-base-model-for-drag-and-srp/results/optimization"
LOCAL_BASE = os.path.abspath("../results/optimization")
NEW_DATA = "cubesat_6u_deploy_data_500_sample_50000"

# Files copied for EVERY state (globals / comparison). No per-seed curves.
GLOBAL_INCLUDES = [
    "all_results.csv",
    "all_seed_metrics.csv",
    "BEST_CONFIG_INFO.txt",
    "parameters_vs_loss.png",
    "all_configs_comparison.png",
    "layers_vs_loss.png",
    "neurons_vs_loss.png",
    "lr_vs_loss.png",
    "best_config_*.png",
]

SSH_SOCKET = "/tmp/fetch_higgs_%r@%h:%p"


def start_ssh_tunnel():
    """Open a persistent SSH connection. Prompts for password once."""
    print("Opening SSH connection (authenticate once)...")
    ret = subprocess.run([
        "ssh", "-M", "-f", "-N",
        "-o", f"ControlPath={SSH_SOCKET}",
        "-o", "ControlPersist=10m",
        SSH_HOST,
    ]).returncode
    if ret != 0:
        print("ERROR: could not open SSH tunnel. Check 'ssh higgs' works.")
    return ret == 0


def stop_ssh_tunnel():
    """Close the persistent SSH connection."""
    subprocess.run([
        "ssh", "-O", "exit",
        "-o", f"ControlPath={SSH_SOCKET}",
        SSH_HOST,
    ], stderr=subprocess.DEVNULL)


def run_rsync(src, dest, includes=None, prune_empty=False):
    """Call rsync (src -> dest). Reuses the shared SSH control socket."""
    ssh_cmd = f"ssh -o ControlPath={SSH_SOCKET}"
    cmd = ["rsync", "-av", "-e", ssh_cmd]
    if prune_empty:
        cmd.append("--prune-empty-dirs")
    if includes:
        cmd.append("--include=*/")
        for pat in includes:
            cmd.append(f"--include={pat}")
        cmd.append("--exclude=*")
    cmd += [src, dest]

    print("  $ " + " ".join(cmd))
    return subprocess.run(cmd).returncode == 0


def parse_avg_winner(txt_path):
    """Return (config_id, [seeds]) of the average winner from BEST_CONFIG_INFO.txt."""
    with open(txt_path, "r", encoding="latin-1") as f:
        text = f.read()
    m = re.search(r"Config ID:\s*(\d+)", text)
    if not m:
        return None, []
    config_id = int(m.group(1))
    seeds = [int(s) for s in re.findall(r"Seed\s+(\d+):", text)]
    if not seeds:
        print(f"    WARNING: no seeds parsed in {txt_path}; defaulting to 0-4")
        seeds = [0, 1, 2, 3, 4]
    return config_id, seeds


def best_config_per_seed(seed_metrics_csv):
    """Return {seed: (config_id, val_loss)} = argmin val_loss for each seed."""
    by_seed = defaultdict(list)
    with open(seed_metrics_csv, "r") as f:
        for r in csv.DictReader(f):
            by_seed[int(r["seed"])].append(
                (float(r["val_loss"]), int(r["config_id"]))
            )
    out = {}
    for seed, items in by_seed.items():
        vl, cid = min(items)
        out[seed] = (cid, vl)
    return out


def compute_pareto_frontier(params, losses):
    """Return indices of Pareto-optimal points (min params, min loss)."""
    sorted_idx = sorted(range(len(params)), key=lambda i: params[i])
    pareto_idx = []
    best_loss = float('inf')
    for i in sorted_idx:
        if losses[i] < best_loss:
            pareto_idx.append(i)
            best_loss = losses[i]
    return pareto_idx


def find_knee_point(p_params, p_losses):
    """Find knee using max perpendicular distance from first-to-last line.
    Works in normalized log-params / loss space."""
    if len(p_params) < 3:
        return 0

    x = [math.log10(p) for p in p_params]
    y = list(p_losses)

    x_min, x_max = min(x), max(x)
    y_min, y_max = min(y), max(y)
    x_range = x_max - x_min if x_max - x_min > 1e-15 else 1.0
    y_range = y_max - y_min if y_max - y_min > 1e-15 else 1.0

    xn = [(v - x_min) / x_range for v in x]
    yn = [(v - y_min) / y_range for v in y]

    # Line from first to last Pareto point
    dx = xn[-1] - xn[0]
    dy = yn[-1] - yn[0]
    line_len = math.sqrt(dx * dx + dy * dy)
    if line_len < 1e-15:
        return 0

    best_dist = -1
    best_i = 0
    for i in range(len(xn)):
        # Perpendicular distance: |cross(line, point - p0)| / |line|
        dist = abs(dx * (yn[0] - yn[i]) - (xn[0] - xn[i]) * dy) / line_len
        if dist > best_dist:
            best_dist = dist
            best_i = i
    return best_i


def pareto_analysis(all_results_csv):
    """Run Pareto analysis on all_results.csv. Returns (best, knee) dicts."""
    rows = []
    with open(all_results_csv, "r") as f:
        for r in csv.DictReader(f):
            rows.append({
                'config_id': int(r['config_id']),
                'layers': int(r['layers']),
                'hidden': int(r['hidden']),
                'parameters': int(r['parameters']),
                'val_loss_mean': float(r['val_loss_mean']),
            })

    params = [r['parameters'] for r in rows]
    losses = [r['val_loss_mean'] for r in rows]

    pareto_idx = compute_pareto_frontier(params, losses)
    p_params = [params[i] for i in pareto_idx]
    p_losses = [losses[i] for i in pareto_idx]

    knee_pi = find_knee_point(p_params, p_losses)
    best_pi = len(pareto_idx) - 1

    knee_row = rows[pareto_idx[knee_pi]]
    best_row = rows[pareto_idx[best_pi]]

    def to_info(r):
        return {'config': r['config_id'], 'layers': r['layers'],
                'hidden': r['hidden'], 'params': r['parameters'],
                'loss': r['val_loss_mean']}

    return to_info(best_row), to_info(knee_row)


def main():
    parser = argparse.ArgumentParser(description="Fetch best-config results from Higgs")
    parser.add_argument("dataset", nargs="?", default=NEW_DATA,
                        help=f"Dataset folder name (default: {NEW_DATA}). "
                             "Pass 'all' to fetch every dataset.")
    args = parser.parse_args()

    dataset = None if args.dataset == "all" else args.dataset
    remote_path = REMOTE_PATH
    local_base = LOCAL_BASE
    if dataset:
        remote_path = f"{REMOTE_PATH}/{dataset}"
        local_base = os.path.join(LOCAL_BASE, dataset)

    print("=" * 70)
    print("Fetching best-config results from Higgs")
    print(f"Remote: {SSH_HOST}:{remote_path}")
    print(f"Local:  {local_base}")
    print("=" * 70)

    if not start_ssh_tunnel():
        return

    os.makedirs(local_base, exist_ok=True)

    # --- 1. Globals / comparison files ---
    print("\n[1/4] Downloading global / comparison files...")
    ok = run_rsync(
        f"{SSH_HOST}:{remote_path}/",
        f"{local_base}/",
        includes=GLOBAL_INCLUDES,
        prune_empty=True,
    )
    if not ok:
        print("ERROR: globals download failed.")
        stop_ssh_tunnel()
        return

    # --- 2. Per state: best config per seed ---
    print("\n[2/4] Winners per state...")
    info_files = sorted(glob.glob(os.path.join(local_base, "**", "BEST_CONFIG_INFO.txt"), recursive=True))
    if not info_files:
        print("ERROR: no BEST_CONFIG_INFO.txt found.")
        stop_ssh_tunnel()
        return

    winners = {}
    for info_path in info_files:
        state_dir = os.path.dirname(info_path)
        rel_dir = os.path.relpath(state_dir, local_base)
        state_label = rel_dir.replace(os.sep, "/")

        avg_id, seeds = parse_avg_winner(info_path)
        if avg_id is None:
            print(f"  {state_label}: could not parse Config ID, skipping")
            continue
        winners[rel_dir] = {'best_id': avg_id, 'seeds': seeds}

        print(f"\n  {state_label}:")
        sm = os.path.join(state_dir, "all_seed_metrics.csv")
        if os.path.exists(sm):
            per_seed = best_config_per_seed(sm)
            for seed in sorted(per_seed):
                cid, vl = per_seed[seed]
                mark = "  <- average winner" if cid == avg_id else ""
                print(f"    seed {seed}: config {cid}{mark}")

    # --- 3. Pareto analysis ---
    print("\n[3/4] Pareto analysis...")
    print(f"\n  {'State':<10s}  {'Best':<28s}  {'Knee':<28s}  {'Ratio':>6s}  {'Loss diff':>10s}")
    print(f"  {'-'*10}  {'-'*28}  {'-'*28}  {'-'*6}  {'-'*10}")

    for rel_dir in winners:
        state_label = rel_dir.replace(os.sep, "/")
        csv_path = os.path.join(local_base, rel_dir, "all_results.csv")
        if not os.path.exists(csv_path):
            print(f"  {state_label:<10s}  NO all_results.csv")
            continue

        best, knee = pareto_analysis(csv_path)
        winners[rel_dir]['knee_id'] = knee['config']

        best_str = f"C{best['config']} {best['layers']}Lx{best['hidden']}H {best['params']}p"
        knee_str = f"C{knee['config']} {knee['layers']}Lx{knee['hidden']}H {knee['params']}p"
        ratio = best['params'] / knee['params'] if knee['params'] > 0 else 0
        loss_pct = (knee['loss'] - best['loss']) / best['loss'] * 100 if best['loss'] > 0 else 0

        print(f"  {state_label:<10s}  {best_str:<28s}  {knee_str:<28s}  {ratio:>5.1f}x  {loss_pct:>+9.1f}%")

    # --- 4. Download best + knee models (all seeds) ---
    print("\n[4/4] Downloading models (best + knee, all seeds)...")
    downloaded = []
    for rel_dir, info in winners.items():
        best_id = info['best_id']
        knee_id = info.get('knee_id', None)
        seeds = info['seeds']

        config_ids = [best_id]
        if knee_id is not None and knee_id != best_id:
            config_ids.append(knee_id)

        for cid in config_ids:
            tag = "best" if cid == best_id else "knee"
            print(f"\n  {rel_dir} -> config_{cid} ({tag})")
            for seed in seeds:
                rel = os.path.join(rel_dir, f"config_{cid}", f"seed_{seed}")
                src = f"{SSH_HOST}:{remote_path}/{rel.replace(os.sep, '/')}/"
                dest = os.path.join(local_base, rel)
                os.makedirs(dest, exist_ok=True)
                if run_rsync(src, dest + "/"):
                    downloaded.append(rel)
                else:
                    print(f"    WARNING: failed to fetch {rel}")

    stop_ssh_tunnel()

    print("\n" + "=" * 70)
    print(f"Done. {len(winners)} states, {len(downloaded)} model folders downloaded.")
    for rel_dir, info in winners.items():
        knee_str = f", knee=config_{info.get('knee_id', '?')}" if info.get('knee_id') else ""
        print(f"  {rel_dir}: best=config_{info['best_id']}{knee_str}")
    print("=" * 70)


if __name__ == "__main__":
    main()
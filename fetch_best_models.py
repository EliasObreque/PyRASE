#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fetch best-config results from Higgs (run in WSL).

For every experiment under results/optimization/<state>/ it:
  1. Downloads the global / comparison files of every state
     (all_results.csv, all_seed_metrics.csv, BEST_CONFIG_INFO.txt and the
     summary .png plots). Per-seed training_curves.png are NOT included, and
     empty directories are pruned so the local tree stays clean.
  2. Prints, per state, the best config of EACH seed (info only) and marks the
     one that matches the average winner.
  3. Downloads the average winner (lowest val_loss_mean, from BEST_CONFIG_INFO)
     for ALL its seeds: config_{id}/seed_*/  -- each seed's best model.

Content-driven: re-run after retraining and it adapts to new winners.
Incremental: rsync only transfers what changed.
"""

import os
import re
import csv
import glob
import argparse
import subprocess
from collections import defaultdict

# ==========================
# CONFIGURATION (edit if paths change)
# ==========================

SSH_HOST = "mndc5@higgs"
REMOTE_PATH = "/hpcfs/home/mndc5/ml-base-model-for-drag-and-srp/results/optimization"
LOCAL_BASE = os.path.abspath("results/optimization")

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


def main():
    parser = argparse.ArgumentParser(description="Fetch best-config results from Higgs")
    parser.add_argument("dataset", nargs="?", default=None,
                        help="Dataset folder name (e.g. cubesat_6u_deploy_data_500_sample_20000). "
                             "If omitted, fetches all datasets.")
    args = parser.parse_args()

    # Scope remote/local paths when a dataset is specified
    remote_path = REMOTE_PATH
    local_base = LOCAL_BASE
    if args.dataset:
        remote_path = f"{REMOTE_PATH}/{args.dataset}"
        local_base = os.path.join(LOCAL_BASE, args.dataset)

    print("=" * 70)
    print("Fetching best-config results from Higgs")
    print(f"Remote: {SSH_HOST}:{remote_path}")
    print(f"Local:  {local_base}")
    print("=" * 70)

    if not start_ssh_tunnel():
        return

    os.makedirs(local_base, exist_ok=True)

    # --- 1. Globals / comparison files for all states (no empty dirs) ---
    print("\n[1/3] Downloading global / comparison files (csv + summary plots)...")
    ok = run_rsync(
        f"{SSH_HOST}:{remote_path}/",
        f"{local_base}/",
        includes=GLOBAL_INCLUDES,
        prune_empty=True,
    )
    if not ok:
        print("ERROR: globals download failed. Check 'ssh higgs' works in WSL.")
        stop_ssh_tunnel()
        return

    # --- 2. Per state: report best config per seed, pick the average winner ---
    print("\n[2/3] Winners per state...")
    info_files = sorted(glob.glob(os.path.join(local_base, "**", "BEST_CONFIG_INFO.txt"), recursive=True))
    if not info_files:
        print("ERROR: no BEST_CONFIG_INFO.txt found locally after step 1.")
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
        winners[rel_dir] = (avg_id, seeds)

        print(f"\n  {state_label}:")
        sm = os.path.join(state_dir, "all_seed_metrics.csv")
        if os.path.exists(sm):
            per_seed = best_config_per_seed(sm)
            for seed in sorted(per_seed):
                cid, vl = per_seed[seed]
                mark = "  <- coincide con el mejor en promedio" if cid == avg_id else ""
                print(f"    seed {seed}: config {cid}{mark}")
        print(f"    average winner (downloaded): config {avg_id}, seeds {seeds}")

    # --- 3. Download the average winner for all its seeds ---
    print("\n[3/3] Downloading average-winner models (all seeds)...")
    downloaded = []
    for rel_dir, (avg_id, seeds) in winners.items():
        print(f"\n{rel_dir} -> config_{avg_id}")
        for seed in seeds:
            rel = os.path.join(rel_dir, f"config_{avg_id}", f"seed_{seed}")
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
    print("=" * 70)


if __name__ == "__main__":
    main()
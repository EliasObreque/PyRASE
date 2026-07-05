#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fetch simulation results from Higgs (run in WSL).

Downloads results/simulations/<dataset>/<sim>/<config>/ for the five
simulations, using one config ID per simulation (order: sim_01..sim_05).
Only the ID is needed; the "config_" prefix is added automatically.

The coupled simulation (sim_05) uses four sub-models (drag_f, drag_t, srp_f,
srp_t). By default its single ID is expanded to the homogeneous folder tag
config_df<id>_dt<id>_sf<id>_st<id>. Pass --coupled to give the four IDs
explicitly (order: df dt sf st) when they differ.

Incremental: rsync only transfers what changed.

Usage:
    python fetch_simulations.py
    python fetch_simulations.py cubesat_6u_deploy_data_500_sample_50000 --configs 7 7 7 7 7
    python fetch_simulations.py <dataset> --configs 7 7 7 7 7 --coupled 20 32 20 20
"""

import os
import glob
import argparse
import subprocess

# ==========================
# CONFIGURATION (edit if paths change)
# ==========================

SSH_HOST = "mndc5@higgs"
REMOTE_PATH = "/hpcfs/home/mndc5/ml-base-model-for-drag-and-srp/results/simulations"
LOCAL_BASE = os.path.abspath("../results/simulations")
NEW_DATA = "cubesat_6u_deploy_data_500_sample_50000"

SSH_SOCKET = "/tmp/fetch_sim_higgs_%r@%h:%p"

# Simulation folders, in the order the 5 config IDs map to.
# kind="single"  -> config_<id>
# kind="coupled" -> config_df<id>_dt<id>_sf<id>_st<id> (or --coupled override)
SIMS = [
    ("sim_01_drag_force", "single"),
    ("sim_02_drag_torque", "single"),
    ("sim_03_srp_force", "single"),
    ("sim_04_srp_torque", "single"),
    ("sim_05_coupled", "coupled"),
]


def build_config_folder(kind, cfg, coupled=None):
    """Map config ID(s) to the on-disk folder name.

    coupled: optional 4-tuple (df, dt, sf, st) overriding a coupled simulation.
    """
    if kind == "coupled":
        if coupled is not None:
            df, dt, sf, st = coupled
            return f"config_df{df}_dt{dt}_sf{sf}_st{st}"
        cfg = str(cfg)
        if cfg.isdigit():
            return f"config_df{cfg}_dt{cfg}_sf{cfg}_st{cfg}"
        return f"config_{cfg}"
    return f"config_{cfg}"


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


def run_rsync(src, dest):
    """Call rsync (src -> dest). Reuses the shared SSH control socket."""
    ssh_cmd = f"ssh -o ControlPath={SSH_SOCKET}"
    cmd = ["rsync", "-avz", "--progress", "-e", ssh_cmd, src, dest]
    print("  $ " + " ".join(cmd))
    return subprocess.run(cmd).returncode == 0


def main():
    parser = argparse.ArgumentParser(description="Fetch simulation results from Higgs")
    parser.add_argument("dataset", nargs="?", default=NEW_DATA,
                        help=f"Dataset folder name (default: {NEW_DATA})")
    parser.add_argument("--configs", nargs=5, default=["7", "7", "7", "7", "7"],
                        metavar=("C1", "C2", "C3", "C4", "C5"),
                        help="Five config IDs, one per simulation in order "
                             "sim_01 sim_02 sim_03 sim_04 sim_05 (default: 7 7 7 7 7)")
    parser.add_argument("--coupled", nargs=4, default=None,
                        metavar=("DF", "DT", "SF", "ST"),
                        help="Override sim_05 with four config IDs in order "
                             "drag_f drag_t srp_f srp_t (e.g. --coupled 20 32 20 20)")
    args = parser.parse_args()

    dataset = args.dataset
    remote_base = f"{REMOTE_PATH}/{dataset}"
    local_base = os.path.join(LOCAL_BASE, dataset)

    # Resolve config folder per simulation and show the mapping.
    plan = []
    for (sim_name, kind), cfg in zip(SIMS, args.configs):
        coupled = args.coupled if kind == "coupled" else None
        plan.append((sim_name, build_config_folder(kind, cfg, coupled)))

    print("=" * 70)
    print("Fetching simulation results from Higgs")
    print(f"Remote: {SSH_HOST}:{remote_base}")
    print(f"Local:  {local_base}")
    print("-" * 70)
    for sim_name, folder in plan:
        print(f"  {sim_name:<20s} -> {folder}")
    print("=" * 70)

    if not start_ssh_tunnel():
        return

    os.makedirs(local_base, exist_ok=True)

    fetched, failed = [], []
    for sim_name, folder in plan:
        rel = f"{sim_name}/{folder}"
        src = f"{SSH_HOST}:{remote_base}/{rel}/"
        dest = os.path.join(local_base, sim_name, folder)
        os.makedirs(dest, exist_ok=True)
        print(f"\n  {rel}")
        if run_rsync(src, dest + "/"):
            fetched.append(rel)
        else:
            print(f"    WARNING: failed to fetch {rel} (does the config folder exist?)")
            failed.append(rel)

    stop_ssh_tunnel()

    n_pkl = len(glob.glob(os.path.join(local_base, "**", "*.pkl"), recursive=True))

    print("\n" + "=" * 70)
    print(f"Done. {len(fetched)}/{len(plan)} simulations fetched, "
          f"{n_pkl} .pkl files now in {local_base}")
    if failed:
        print("Failed:")
        for rel in failed:
            print(f"  {rel}")
    print("=" * 70)


if __name__ == "__main__":
    main()
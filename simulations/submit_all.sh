#!/bin/bash
#=========================================
# Submit all 5 simulation scenarios to Higgs
# Usage: bash simulations/submit_all.sh [DURATION_MIN] [OUTPUT_DT_SEC] [METHOD]
#   defaults: 1440 min (24h), 0.5 s, RK45
#=========================================

DURATION=${1:-1440}
DT=${2:-0.5}
METHOD=${3:-RK45}

echo "Submitting: duration=${DURATION}min, output-dt=${DT}s, method=${METHOD}"

# Sim 01: Drag force - orbit (adaptive integrator)
sbatch --job-name=sim01_drag_f \
       --output=results/simulations/sim01_%j.out \
       --error=results/simulations/sim01_%j.err \
       --partition=cpu \
       --nodes=1 \
       --cpus-per-task=32 \
       --time=24:00:00 \
       --wrap="python simulations/sim_01_drag_force.py --duration ${DURATION} --output-dt ${DT} --method ${METHOD}"

# Sim 02: Drag torque - attitude (adaptive integrator)
sbatch --job-name=sim02_drag_t \
       --output=results/simulations/sim02_%j.out \
       --error=results/simulations/sim02_%j.err \
       --partition=cpu \
       --nodes=1 \
       --cpus-per-task=32 \
       --time=72:00:00 \
       --wrap="python simulations/sim_02_drag_torque.py --duration ${DURATION} --output-dt ${DT} --method ${METHOD}"

# Sim 03: SRP force - orbit (adaptive integrator)
sbatch --job-name=sim03_srp_f \
       --output=results/simulations/sim03_%j.out \
       --error=results/simulations/sim03_%j.err \
       --partition=cpu \
       --nodes=1 \
       --cpus-per-task=32 \
       --time=24:00:00 \
       --wrap="python simulations/sim_03_srp_force.py --duration ${DURATION} --output-dt ${DT} --method ${METHOD}"

# Sim 04: SRP torque - attitude (adaptive integrator)
sbatch --job-name=sim04_srp_t \
       --output=results/simulations/sim04_%j.out \
       --error=results/simulations/sim04_%j.err \
       --partition=cpu \
       --nodes=1 \
       --cpus-per-task=32 \
       --time=72:00:00 \
       --wrap="python simulations/sim_04_srp_torque.py --duration ${DURATION} --output-dt ${DT} --method ${METHOD}"

# Sim 05: Coupled orbit+attitude (adaptive integrator)
sbatch --job-name=sim05_coupled \
       --output=results/simulations/sim05_%j.out \
       --error=results/simulations/sim05_%j.err \
       --partition=cpu \
       --nodes=1 \
       --cpus-per-task=32 \
       --time=96:00:00 \
       --wrap="python simulations/sim_05_coupled.py --duration ${DURATION} --output-dt ${DT} --method ${METHOD}"

echo "All jobs submitted. Monitor with: squeue -u \$USER"
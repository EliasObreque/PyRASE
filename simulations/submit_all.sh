#!/bin/bash
#=========================================
# Submit all 5 simulation scenarios to Higgs
# Usage: bash simulations/submit_all.sh [DURATION_MIN] [DT_SEC]
#   defaults: 1440 min (24h), 0.1 s
#=========================================

DURATION=${1:-1440}
DT=${2:-0.1}
SAVE_EVERY=${3:-10}

echo "Submitting simulations: duration=${DURATION} min, dt=${DT} s"

# Sim 01: Drag force - orbit (250, 350, 450 km)
sbatch --job-name=sim01_drag_f \
       --output=results/simulations/sim01_%j.out \
       --error=results/simulations/sim01_%j.err \
       --partition=cpu \
       --nodes=1 \
       --cpus-per-task=32 \
       --time=72:00:00 \
       --wrap="python simulations/sim_01_drag_force.py --duration ${DURATION} --dt ${DT} --save-every ${SAVE_EVERY}"

# Sim 02: Drag torque - attitude (250, 350, 450 km)
sbatch --job-name=sim02_drag_t \
       --output=results/simulations/sim02_%j.out \
       --error=results/simulations/sim02_%j.err \
       --partition=cpu \
       --nodes=1 \
       --cpus-per-task=32 \
       --time=72:00:00 \
       --wrap="python simulations/sim_02_drag_torque.py --duration ${DURATION} --dt ${DT} --save-every ${SAVE_EVERY}"

# Sim 03: SRP force - orbit (500, 1000, 1500 km)
sbatch --job-name=sim03_srp_f \
       --output=results/simulations/sim03_%j.out \
       --error=results/simulations/sim03_%j.err \
       --partition=cpu \
       --nodes=1 \
       --cpus-per-task=32 \
       --time=72:00:00 \
       --wrap="python simulations/sim_03_srp_force.py --duration ${DURATION} --dt ${DT} --save-every ${SAVE_EVERY}"

# Sim 04: SRP torque - attitude (500, 1000, 1500 km)
sbatch --job-name=sim04_srp_t \
       --output=results/simulations/sim04_%j.out \
       --error=results/simulations/sim04_%j.err \
       --partition=cpu \
       --nodes=1 \
       --cpus-per-task=32 \
       --time=72:00:00 \
       --wrap="python simulations/sim_04_srp_torque.py --duration ${DURATION} --dt ${DT} --save-every ${SAVE_EVERY}"

# Sim 05: Coupled (500 km, drag+SRP+J2+GG)
sbatch --job-name=sim05_coupled \
       --output=results/simulations/sim05_%j.out \
       --error=results/simulations/sim05_%j.err \
       --partition=cpu \
       --nodes=1 \
       --cpus-per-task=32 \
       --time=96:00:00 \
       --wrap="python simulations/sim_05_coupled.py --duration ${DURATION} --dt ${DT} --save-every ${SAVE_EVERY}"

echo "All jobs submitted. Monitor with: squeue -u \$USER"
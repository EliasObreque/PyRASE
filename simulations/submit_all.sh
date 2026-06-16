#!/bin/bash
#=========================================
# Submit all 5 simulation scenarios to Higgs
# Usage:
#   bash simulations/submit_all.sh <DATASET> <GEOMETRY> [CONFIG] [DURATION_MIN] [OUTPUT_DT_SEC] [METHOD]
# Defaults: CONFIG=7, DURATION=1440 (24h), DT=0.5, METHOD=RK45
#=========================================

DATASET=${1:?Usage: submit_all.sh <DATASET> <GEOMETRY> [CONFIG] [DURATION] [DT] [METHOD]}
GEOMETRY=${2:?Usage: submit_all.sh <DATASET> <GEOMETRY> [CONFIG] [DURATION] [DT] [METHOD]}
CONFIG=${3:-7}
DURATION=${4:-1440}
DT=${5:-0.5}
METHOD=${6:-RK45}

mkdir -p results/simulations

ENV_PREFIX="module purge && module load foss/2025a && source .venv/bin/activate && export MPLBACKEND=Agg PYVISTA_OFF_SCREEN=true PYTHONUNBUFFERED=1"

echo "Dataset=${DATASET} Geometry=${GEOMETRY} Config=${CONFIG} Duration=${DURATION}min DT=${DT}s Method=${METHOD}"

# Sim 01: Drag force - orbit
sbatch --job-name=sim01_drag_f \
       --output=results/simulations/sim01_%j.out \
       --error=results/simulations/sim01_%j.err \
       --partition=cpu --nodes=1 --cpus-per-task=32 --time=24:00:00 \
       --wrap="${ENV_PREFIX} && python simulations/sim_01_drag_force.py --dataset ${DATASET} --geometry ${GEOMETRY} --config ${CONFIG} --duration ${DURATION} --output-dt ${DT} --method ${METHOD}"

# Sim 02: Drag torque - attitude
sbatch --job-name=sim02_drag_t \
       --output=results/simulations/sim02_%j.out \
       --error=results/simulations/sim02_%j.err \
       --partition=cpu --nodes=1 --cpus-per-task=32 --time=72:00:00 \
       --wrap="${ENV_PREFIX} && python simulations/sim_02_drag_torque.py --dataset ${DATASET} --geometry ${GEOMETRY} --config ${CONFIG} --duration ${DURATION} --output-dt ${DT} --method ${METHOD}"

# Sim 03: SRP force - orbit
sbatch --job-name=sim03_srp_f \
       --output=results/simulations/sim03_%j.out \
       --error=results/simulations/sim03_%j.err \
       --partition=cpu --nodes=1 --cpus-per-task=32 --time=24:00:00 \
       --wrap="${ENV_PREFIX} && python simulations/sim_03_srp_force.py --dataset ${DATASET} --geometry ${GEOMETRY} --config ${CONFIG} --duration ${DURATION} --output-dt ${DT} --method ${METHOD}"

# Sim 04: SRP torque - attitude
sbatch --job-name=sim04_srp_t \
       --output=results/simulations/sim04_%j.out \
       --error=results/simulations/sim04_%j.err \
       --partition=cpu --nodes=1 --cpus-per-task=32 --time=72:00:00 \
       --wrap="${ENV_PREFIX} && python simulations/sim_04_srp_torque.py --dataset ${DATASET} --geometry ${GEOMETRY} --config ${CONFIG} --duration ${DURATION} --output-dt ${DT} --method ${METHOD}"

# Sim 05: Coupled orbit+attitude
sbatch --job-name=sim05_coupled \
       --output=results/simulations/sim05_%j.out \
       --error=results/simulations/sim05_%j.err \
       --partition=cpu --nodes=1 --cpus-per-task=32 --time=96:00:00 \
       --wrap="${ENV_PREFIX} && python simulations/sim_05_coupled.py --dataset ${DATASET} --geometry ${GEOMETRY} --config-drag-f ${CONFIG} --config-drag-t ${CONFIG} --config-srp-f ${CONFIG} --config-srp-t ${CONFIG} --duration ${DURATION} --output-dt ${DT} --method ${METHOD}"

echo "All jobs submitted. Monitor with: squeue -u \$USER"

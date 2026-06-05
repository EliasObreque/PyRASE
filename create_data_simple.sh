#!/bin/bash
#SBATCH --job-name=cubesat-drag-srp
#SBATCH --output=cubesat-%j.out
#SBATCH --error=cubesat-%j.err
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=03:00:00

cd /hpcfs/home/mndc5/ml-base-model-for-drag-and-srp/

module purge
module load foss/2025a
source .venv/bin/activate

export ENABLE_IERS_LOAD=false
export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg
export PYVISTA_OFF_SCREEN=true
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

python create_training_data_simple.py
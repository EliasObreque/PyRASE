#!/bin/bash
#SBATCH --job-name=ann-drag-srp
#SBATCH --output=ann-train-%j.out
#SBATCH --error=ann-train-%j.err
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=24:00:00

cd /hpcfs/home/mndc5/ml-base-model-for-drag-and-srp/

module purge
module load foss/2025a
source .venv/bin/activate

# One thread per process: parallelism is across workers, not within
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg

# Usage: sbatch -J <name> submit_train.sh [DATASET] [EPOCHS]
#   DATASET : dataset name (stem) or path. If omitted, the script's own
#             default dataset is used.
#   EPOCHS  : number of training epochs (default: 1000)
DATASET=${1:-}
EPOCHS=${2:-1000}

echo "Training with ${EPOCHS} epochs"

if [ -n "${DATASET}" ]; then
    echo "Dataset: ${DATASET}"
    python optimal_ann_parallel_v2.py --data "${DATASET}" --epochs "${EPOCHS}"
else
    echo "Dataset: <script default>"
    python optimal_ann_parallel_v2.py --epochs "${EPOCHS}"
fi
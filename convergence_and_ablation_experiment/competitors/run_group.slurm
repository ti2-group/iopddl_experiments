#!/bin/bash
#SBATCH --job-name=iopddl-contest
#SBATCH --partition=short,long
#SBATCH --exclusive
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=slurm/group-%A_%a.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ulimit -s unlimited
"${PYTHON:-python3}" run.py "$SLURM_ARRAY_TASK_ID" "${1:-group}"

#!/bin/bash
#SBATCH --job-name=iopddl-lb
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --hint=nomultithread
set -euo pipefail

# run.py --slurm passes the interpreter and CLI options in "$@".
instances=ABCDEFGHIJKLMNOPQRSTUVWXY
# Limit library threads. CP-SAT sets its own worker count from config.json.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec srun --cpu-bind=cores -c "$SLURM_CPUS_PER_TASK" "$@" "${instances:SLURM_ARRAY_TASK_ID:1}"

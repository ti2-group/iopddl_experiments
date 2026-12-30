#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --hint=nomultithread
#SBATCH --output=crosscuts/work/logs/%x-%A_%a.log
set -euo pipefail
ulimit -c 0
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
exec srun --mem=0 -c "$SLURM_CPUS_PER_TASK" --cpu-bind=cores "${PYTHON:-.venv-cpu/bin/python}" -B \
  "crosscuts/${1:?}.py" "${@:2}" "$SLURM_ARRAY_TASK_ID"

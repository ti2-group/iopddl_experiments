#!/bin/bash
#SBATCH --job-name=cc-prepare
#SBATCH --array=0-3
#SBATCH --mem=24G
#SBATCH --cpus-per-task=1
#SBATCH --time=00:20:00
#SBATCH --output=crosscuts/work/logs/prepare-%A_%a.log
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
pairs=(CM DN EO IR)
"${PYTHON:-.venv-cpu/bin/python}" -B crosscuts/prepare.py "${IOPDDL_BENCHMARK_DIR:-../benchmarks}" "${pairs[SLURM_ARRAY_TASK_ID]}"

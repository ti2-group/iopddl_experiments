#!/bin/bash
#SBATCH --partition=short,standard,long
#SBATCH --constraint=cpu8360y
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=00:35:00
#SBATCH --output=logs/%A_%a.log
set -euo pipefail
ulimit -c 0
cd "${SLURM_SUBMIT_DIR:?}"
export PATH="$HOME/.local/bin:$PATH"
export OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python=${PYTHON:-python3}
if [[ $1 == smoke ]]; then
    set -- smoke.py
else
    set -- run.py "$1"
fi
srun --mem=0 -c 8 --cpu-bind=verbose,cores "$python" "$@"

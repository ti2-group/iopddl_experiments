#!/bin/bash
#SBATCH --job-name=iopddl-w-summary
#SBATCH --partition=short,long
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:02:00
#SBATCH --output=slurm/summary-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
output=${IOPDDL_W_OUT:-"$PWD/output"}
"${PYTHON:-python3}" analyze.py > "$output/summary.txt"
cat "$output/summary.txt"

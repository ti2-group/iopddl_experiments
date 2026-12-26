#!/bin/bash
#SBATCH --job-name=xla-report
#SBATCH --partition=short,standard,long
#SBATCH --mem=2G
#SBATCH --time=00:05:00
#SBATCH --output=report-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
output=${IOPDDL_XLA_OUT:-"$PWD/output"}
ids=$(awk '{print $2}' "$output/arrays.txt" | paste -sd, -)
sacct -XnP -j "$ids" -o JobID,State,NodeList,AllocTRES > "$output/accounting.txt"
sha256sum --quiet -c "$output/campaign.sha256"
"${PYTHON:-python3}" -B report.py

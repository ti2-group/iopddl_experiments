#!/bin/bash
#SBATCH --job-name=iopddl-public-summary
#SBATCH --partition=short
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=work/slurm/summary-%j.out
#SBATCH --error=work/slurm/summary-%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
python3 summarize.py --work

#!/bin/bash
#SBATCH --partition=short,long
#SBATCH --exclusive
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --array=0-9

set -euo pipefail
if [[ -n ${SLURM_SUBMIT_DIR:-} ]]; then
    # Slurm executes a spooled copy. Submit from the repository root.
    here="$SLURM_SUBMIT_DIR/convergence_and_ablation_experiment"
    if [[ -f "$SLURM_SUBMIT_DIR/run_penalties.sh" ]]; then here="$SLURM_SUBMIT_DIR"; fi
else
    here=$(dirname "$0")
fi
exec bash "$here/run_penalties.sh" global

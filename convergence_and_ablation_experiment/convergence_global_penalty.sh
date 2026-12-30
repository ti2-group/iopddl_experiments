#!/bin/bash
#SBATCH --partition=short,long
#SBATCH --exclusive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --hint=nomultithread
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --array=0-9

set -euo pipefail
launcher=()
if [[ -n ${SLURM_SUBMIT_DIR:-} ]]; then
    launcher=(srun --ntasks=1 --exact --mem=0 --cpu-bind=cores -c 8)
    # Slurm executes a spooled copy. Submit from the repository root.
    here="$SLURM_SUBMIT_DIR/convergence_and_ablation_experiment"
    if [[ -f "$SLURM_SUBMIT_DIR/run_penalties.sh" ]]; then here="$SLURM_SUBMIT_DIR"; fi
else
    here=$(dirname "$0")
fi
exec "${launcher[@]}" bash "$here/run_penalties.sh" global

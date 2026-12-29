#!/bin/bash
#SBATCH --job-name=xla-seed-build
#SBATCH --partition=short,standard,long
#SBATCH --constraint=cpu8360y
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:40:00
#SBATCH --output=build-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
exec bash build.sh --jobs="${SLURM_CPUS_PER_TASK:?}" --local_ram_resources=60000

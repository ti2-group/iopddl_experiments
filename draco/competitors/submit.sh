#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p slurm
phase=${1:-group}
case "$phase" in
    group) tasks=0-39 ;;
    morozov_extra|morozov_no_cutoff) tasks=0-9 ;;
    *) printf 'Unknown phase %s\n' "$phase" >&2; exit 2 ;;
esac
sbatch --parsable --array="$tasks%${CONCURRENT_JOBS:-8}" run_group.slurm "$phase"

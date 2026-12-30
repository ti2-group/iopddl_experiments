#!/bin/bash
# Shared driver for local runs and the two ten-seed Slurm arrays.
set -euo pipefail
mode=${1:?nodes or global}
case "$mode" in
    nodes) suffix= ;;
    global) suffix=_global ;;
    *) exit 2 ;;
esac
root=$(cd "$(dirname "$0")/.." && pwd)
solver="$root/.venv-cpu/bin/iopddl"
benchmarks=${IOPDDL_BENCHMARK_DIR:-"$root/../benchmarks"}
output=${IOPDDL_CONVERGENCE_OUT:-"$root/convergence_and_ablation_experiment/work"}
seeds=(1 43 1457 789 2468 3579 9876 5432 6543 8765)
seed=${seeds[${SLURM_ARRAY_TASK_ID:-0}]}
dir="$output/s$seed"
mkdir -p "$dir"
test -x "$solver" || { echo 'Run bash setup-wheel.sh first' >&2; exit 1; }
(cd "$root" && sha256sum --quiet -c .venv-cpu/lock.sha256 .venv-cpu/solvers.sha256)
instances=({A..Y})
for i in "${!instances[@]}"; do
    name=${instances[i]}
    seconds=$((60 * (1 + i / 5)))
    inner=12
    if [[ $name == W ]]; then inner=30; fi
    log="$dir/${name}${suffix}_solver.out"
    input="$benchmarks/asplos-2025-iopddl-$name.json"
    test -f "$input" || { echo "Missing $input" >&2; exit 1; }
    echo "Processing $name, seed $seed, $mode"
    "$solver" "$input" "$seconds" -j 8 -s "$seed" -t "$inner" -w "$mode" > "$log"
done

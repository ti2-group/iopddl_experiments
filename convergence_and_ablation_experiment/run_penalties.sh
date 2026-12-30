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
if [[ -n ${IOPDDL_INSTANCE:-} && ! $IOPDDL_INSTANCE =~ ^[A-Y]$ ]]; then
    echo "IOPDDL_INSTANCE must be one letter from A through Y" >&2
    exit 2
fi
while read -r name seconds inner; do
    if [[ -n ${IOPDDL_INSTANCE:-} && $name != "$IOPDDL_INSTANCE" ]]; then continue; fi
    [[ $inner == 12 ]] || { echo "Unexpected inner timeout for $name" >&2; exit 1; }
    log="$dir/${name}${suffix}_solver.out"
    input="$benchmarks/asplos-2025-iopddl-$name.json"
    test -f "$input" || { echo "Missing $input" >&2; exit 1; }
    echo "Processing $name, seed $seed, $mode"
    "$solver" "$input" "$seconds" -j 8 -s "$seed" -t "$inner" -w "$mode" --trace-greedy \
        --solution-out "${log%.out}.json" > "$log" </dev/null
done < "$root/lagrange_baseline_experiment/instances.tsv"

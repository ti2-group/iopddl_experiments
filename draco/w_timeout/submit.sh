#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export IOPDDL_W_OUT=${IOPDDL_W_OUT:-"$PWD/output"}
mkdir -p build "$IOPDDL_W_OUT"
mkdir "$IOPDDL_W_OUT/raw" "$IOPDDL_W_OUT/slurm"
unzip -oq ../../solver/bin/iopddl.zip -d build
chmod u+x build/iopddl
if [[ -z ${IOPDDL_W_BENCHMARK:-} ]]; then
    benchmark_dir=${IOPDDL_BENCHMARK_DIR:-../../../benchmarks}
    zstd -q -d -c "$benchmark_dir/asplos-2025-iopddl-W.json.zst" > asplos-2025-iopddl-W.json
fi
evaluation=$(sbatch --parsable --output="$IOPDDL_W_OUT/slurm/%A_%a.log" run.slurm)
summary=$(sbatch --parsable --output="$IOPDDL_W_OUT/slurm/summary-%j.log" --dependency="afterany:${evaluation%%;*}" summarize.slurm)
printf 'evaluation=%s\nsummary=%s\n' "$evaluation" "$summary"

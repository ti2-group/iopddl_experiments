#!/bin/bash
# Run from a fresh experiment directory after a successful smoke test.
set -euo pipefail
test -f build.sha256
sha256sum --quiet -c build.sha256
binary=.venv/bin/jax-iopddl-contest
digest=$(sha256sum "$binary" | cut -d' ' -f1)
grep -qx "Native 9.12 passed $digest" "check-${1:?smoke job id}.log"
mkdir -p logs
output=${IOPDDL_XLA_OUT:-"$PWD/output/ortools-9.12"}
mkdir -p "$output"
mkdir "$output/runs"
sha256sum run.py run.slurm smoke.py submit.sh "$binary" \
  ../../lower_bounds/run.py > "$output/campaign.sha256"
id=$(sbatch --parsable --job-name=xla-native --array="0-249%3" run.slurm native)
printf 'Native array %s\n' "$id"
report_id=$(sbatch --parsable --dependency="afterany:${id%%;*}" collect.slurm)
printf 'Report job %s\n' "$report_id"

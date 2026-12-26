#!/bin/bash
# Run from a fresh experiment directory after a successful smoke test.
set -euo pipefail
test -f build.sha256
sha256sum --quiet -c build.sha256
grep -qx 'Both encodings passed' "check-${1:?smoke job id}.log"
mkdir -p logs
output=${IOPDDL_XLA_OUT:-"$PWD/output"}
mkdir -p "$output"
mkdir "$output/runs"
sha256sum run.py run.slurm smoke.py submit.sh bin/seeded_contest \
  "${VALIDATOR:-../competitors/build/lens/convergence_validate}" > "$output/campaign.sha256"
array_ids=()
for arm in native segment; do
    parallel=3
    if [[ $arm == segment ]]; then parallel=5; fi
    id=$(sbatch --parsable --job-name="xla-$arm" --array="0-249%$parallel" run.slurm "$arm")
    array_ids+=("${id%%;*}")
    printf '%s array: %s\n' "$arm" "${id%%;*}"
done
report_id=$(sbatch --parsable --dependency="afterany:${array_ids[0]}:${array_ids[1]}" collect.slurm)
printf 'Report job: %s\n' "${report_id%%;*}"

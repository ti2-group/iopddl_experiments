#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export IOPDDL_BINARY="$PWD/../.venv-cpu/bin/iopddl"
test -x "$IOPDDL_BINARY" || { echo 'Run bash setup-wheel.sh first' >&2; exit 1; }
(cd .. && sha256sum --quiet -c .venv-cpu/lock.sha256 .venv-cpu/solvers.sha256)
mkdir -p work/{slurm,raw,status,tmp,results}
sha256sum "$IOPDDL_BINARY" > work/solver.sha256

run_job=$(sbatch --parsable evaluate.slurm)
summary_job=$(sbatch --parsable --dependency="afterany:${run_job}" summarize.slurm)
echo "evaluate=${run_job}"
echo "summary=${summary_job}"

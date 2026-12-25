#!/usr/bin/env bash
# Verify one saved case, or replay the complete two-device matrix.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$(realpath "$1")"
run=$(realpath "$2")
source "$here/wheel.env"
test "$(cat "$WHEEL_ENV/wheel-source.txt")" = "$WHEEL_COMMIT"
(cd "$WHEEL_ENV"; sha256sum --quiet -c wheel-install.sha256)
unset PYTHONPATH PYTHONHOME XLA_PYTHON_CLIENT_MEM_FRACTION
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}" XLA_CLIENT_MEM_FRACTION=0.97
source "$here/calibration-2.sh"
ulimit -c 0
exec 9>"$run/rubrecht-gpu.lock"
flock -n 9
check_idle() {
    local active
    active=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
    if [[ -n "$active" ]]; then
        printf 'The rubrecht GPUs are in use. Resume this command when they are idle.\n' >&2
        exit 1
    fi
}
check_idle
python="$WHEEL_ENV/bin/python"
cmd=("$python" "$here/measure.py" --run "$run" --mesh 2 --checkpoint "$CHECKPOINT")
if [[ $# == 5 ]]; then
    exec "${cmd[@]}" --arm "$3" --solver "$4" --seed "$5"
fi
test "$#" = 2
failed=0
for arm in untied exact; do
    for solver in iopddl request; do
        for seed in {1..10}; do
            check_idle
            "${cmd[@]}" --arm "$arm" --solver "$solver" --seed "$seed" || failed=1
        done
    done
done
exit "$failed"

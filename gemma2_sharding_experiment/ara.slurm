#!/usr/bin/env bash
# Stage-specific CPU, memory, node and GPU requests are set by schedule.sh.
set -euo pipefail
stage=$1
config=$2
run=$3
here=$4
mesh=${5:-}
source "$config"
source "$here/wheel.env"
module load intel/python/2025.0.0 nvidia/cuda/12.4.0
export PATH="$WHEEL_ENV/bin:$PATH"
unset PYTHONPATH PYTHONHOME XLA_PYTHON_CLIENT_MEM_FRACTION
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
ulimit -c 0
test "$(cat "$WHEEL_ENV/wheel-source.txt")" = "$WHEEL_COMMIT"
test "$(cat "$REQUEST_TOOLS/request-source.txt")" = "$WHEEL_COMMIT"
(cd "$WHEEL_ENV"; sha256sum --quiet -c wheel-install.sha256)
(cd "$REQUEST_TOOLS"; sha256sum --quiet -c request-tools.sha256)
python="$WHEEL_ENV/bin/python"
index=$SLURM_ARRAY_TASK_ID
meshes=(2 4 8)
arms=(untied exact)
solvers=(iopddl request)

case "$stage" in
prepare) mesh=${meshes[index]} ;;
solve) mesh=${meshes[index / 40]} ;;
measure) ;;
*) exit 2 ;;
esac
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export XLA_FLAGS="--xla_gpu_cuda_data_dir=$(dirname "$(dirname "$(command -v nvcc)")") --xla_gpu_enable_command_buffer="
source "$here/calibration-$mesh.sh"
if [[ $mesh == 4 || $mesh == 8 ]]; then
    export XLA_CLIENT_MEM_FRACTION=0.90 NCCL_CUMEM_ENABLE=0 NCCL_CUMEM_HOST_ENABLE=0
    export NCCL_BUFFSIZE=1048576 NCCL_MAX_NCHANNELS=4
    if [[ $mesh == 8 ]]; then export NCCL_BUFFSIZE=262144 NCCL_MAX_NCHANNELS=2; fi
    XLA_FLAGS+=" --xla_gpu_execution_terminate_timeout=120s --xla_gpu_enable_nccl_comm_splitting=false"
fi
if [[ $mesh == 2 ]]; then export XLA_CLIENT_MEM_FRACTION=0.97; fi

if [[ $stage == prepare ]]; then
    exec "$python" "$here/optimize.py" prepare --run "$run" --mesh "$mesh" \
        --request-tools "$REQUEST_TOOLS" --checkpoint "$CHECKPOINT"
fi

arm=${arms[index / 20 % 2]}
solver=${solvers[index / 10 % 2]}
seed=$((index % 10 + 1))
trial=(--run "$run" --mesh "$mesh" --arm "$arm" --solver "$solver" --seed "$seed")
if [[ $stage == solve ]]; then
    exec "$python" "$here/optimize.py" solve "${trial[@]}" --request-tools "$REQUEST_TOOLS"
fi
exec "$python" "$here/measure.py" "${trial[@]}" --checkpoint "$CHECKPOINT"

#!/usr/bin/env bash
# Build the capture plugin and request probe from the pinned CUDA wheel source.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/wheel.env"
source_repo=$(realpath "$1")
work=$(realpath -m "$2")
test "$(git -C "$source_repo" rev-parse HEAD)" = "$WHEEL_COMMIT"
test -z "$(git -C "$source_repo" status --porcelain --untracked-files=no)"
"$source_repo/integrations/modern_jax/prepare_sources.sh" "$work"
python "$here/prepare_request_tools.py" "$work/xla"
cd "$work/jax"
python build/build.py build --wheels=jax-cuda-plugin --cuda_version=12.4.1 \
    --cuda_compute_capabilities=sm_60,sm_70,sm_80,compute_86 \
    --local_xla_path="$work/xla" --output_path="$work/capture-wheel" \
    --bazel_options=--jobs="${BUILD_JOBS:-8}"
uv pip install --no-deps --target "$work/capture" --python "$(command -v python)" "$work"/capture-wheel/*.whl
"${BAZEL:-bazel}" build --jobs="${BUILD_JOBS:-8}" \
    --override_module="xla=$work/xla" --override_repository="xla=$work/xla" \
    --config=cuda_libraries_from_stubs \
    @xla//xla/hlo/experimental/auto_sharding:gemma_request_probe
cp bazel-bin/external/xla+/xla/hlo/experimental/auto_sharding/gemma_request_probe "$work/"
printf '%s\n' "$WHEEL_COMMIT" > "$work/request-source.txt"
(cd "$work"; sha256sum gemma_request_probe capture/jax_plugins/xla_cuda12/xla_cuda_plugin.so > request-tools.sha256)

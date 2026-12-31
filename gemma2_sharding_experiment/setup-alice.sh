#!/usr/bin/env bash
# Install the complete published Alice wheel bundle over the locked runtime dependencies.
set -euo pipefail

if [[ $# != 2 ]]; then
    echo "Usage: $0 WHEELHOUSE VENV" >&2
    exit 2
fi
wheelhouse=$(realpath "$1")
venv=$(realpath -m "$2")
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

shopt -s nullglob
patterns=(
    'jax-*.whl'
    'jaxlib-*.whl'
    'jax_iopddl-0.1.0rc12-*.whl'
    'jax_cuda12_pjrt-*.whl'
    'jax_cuda12_plugin-*.whl'
)
selected=()
(
    cd "$wheelhouse"
    sha256sum --strict --check SHA256SUMS
)
for pattern in "${patterns[@]}"; do
    matches=("$wheelhouse"/$pattern)
    if [[ ${#matches[@]} != 1 ]]; then
        echo "Expected exactly one wheel for $pattern" >&2
        exit 1
    fi
    if ! awk -v file="$(basename "${matches[0]}")" '$2 == file || $2 == "*" file { found=1 } END { exit !found }' \
        "$wheelhouse/SHA256SUMS"; then
        echo "Missing checksum for ${matches[0]}" >&2
        exit 1
    fi
    selected+=("${matches[0]}")
done

cd "$root"
UV_PROJECT_ENVIRONMENT="$venv" uv sync --locked --only-group gemma2 --python 3.12 \
    --no-install-package jax --no-install-package jaxlib --no-install-package jax-iopddl \
    --no-install-package jax-cuda12-pjrt --no-install-package jax-cuda12-plugin
uv pip install --reinstall --no-deps --python "$venv/bin/python" "${selected[@]}"
cp "$wheelhouse/SHA256SUMS" "$venv/alice-wheel-sha256.txt"
JAX_PLATFORMS=cpu "$venv/bin/python" - <<'PY'
from importlib.metadata import version
from jax_iopddl import Assignment, ShardingProblem

assert version("jax-iopddl") == "0.1.0rc12"
assert hasattr(ShardingProblem, "objective_offset")
assert hasattr(Assignment, "reported_objective")
for package in ("jax", "jaxlib", "jax-iopddl", "jax-cuda12-pjrt", "jax-cuda12-plugin"):
    print(package, version(package))
PY

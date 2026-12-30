#!/bin/bash
# Install the two CPU solvers without pulling in the GPU stack.
set -euo pipefail
wheel=$(realpath "${1:?path to the jax-iopddl wheel}")
cd "$(dirname "$0")"
python=${PYTHON:-python3.12}
test ! -e .venv || { echo 'Use a fresh checkout for a new wheel' >&2; exit 1; }
"$python" -m venv --without-pip .venv
uv pip install --no-deps --python .venv/bin/python "$wheel"
.venv/bin/jax-iopddl-contest --version | grep -E '^OR_TOOLS 9\.12\.'
sha256sum .venv/bin/{iopddl,jax-iopddl-contest} > build.sha256
sha256sum "$wheel" > .venv/wheel.sha256

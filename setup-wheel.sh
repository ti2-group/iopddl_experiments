#!/bin/bash
# Keep the CPU tools separate from the archived standalone and GPU environments.
set -euo pipefail
wheel=$(realpath "${1:?path to the combined jax-iopddl wheel}")
cd "$(dirname "$0")"
env="$PWD/.venv-cpu"
test ! -e "$env" || { echo "Use a fresh checkout for a new wheel: $env already exists" >&2; exit 1; }
"${PYTHON:-python3.12}" -m venv --without-pip "$env"
uv pip install --no-deps --python "$env/bin/python" "$wheel"
# The lower-bound CP-SAT formulation is a separate Python dependency.
uv pip install --python "$env/bin/python" ortools==9.12.4544
"$env/bin/iopddl" -h | grep -F -- '-w <nodes|global>'
"$env/bin/jax-iopddl-contest" --version | grep -E '^OR_TOOLS 9\.12\.'
"$env/bin/python" -I lower_bounds/wheel/test_wheel.py
sha256sum "$wheel" > "$env/wheel.sha256"
sha256sum .venv-cpu/bin/{iopddl,jax-iopddl-contest} > "$env/solvers.sha256"

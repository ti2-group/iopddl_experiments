#!/bin/bash
# Keep CPU experiments and GPU replay in separate environments.
set -euo pipefail
cd "$(dirname "$0")"
if (( $# )); then
    echo "Usage: bash setup-wheel.sh (installs the published wheel from uv.lock)" >&2
    exit 2
fi
if [[ $(uname -s) != Linux || $(uname -m) != x86_64 ]]; then
    echo 'The combined wheel requires Linux x86-64. See README.md for Docker.' >&2
    exit 1
fi
export UV_PROJECT_ENVIRONMENT="$PWD/.venv-cpu"
uv sync --locked --python 3.12 --group cpu --no-install-package jax --no-install-package jaxlib
.venv-cpu/bin/iopddl -h | grep -F -- '-w <nodes|global>'
.venv-cpu/bin/jax-iopddl-contest --version | grep -E '^OR_TOOLS 9\.12\.'
.venv-cpu/bin/python -I lower_bounds/test_toulbar.py
sha256sum .venv-cpu/bin/{iopddl,jax-iopddl-contest} > .venv-cpu/solvers.sha256
sha256sum uv.lock > .venv-cpu/lock.sha256

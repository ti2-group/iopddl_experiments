#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
if (( $# )); then echo 'Usage: bash setup.sh' >&2; exit 2; fi
if [[ ! -f .venv-cpu/solvers.sha256 ]] || ! sha256sum --quiet -c .venv-cpu/lock.sha256; then
    bash setup-wheel.sh
fi
sha256sum --quiet -c .venv-cpu/solvers.sha256
.venv-cpu/bin/jax-iopddl-contest --version | grep -E '^OR_TOOLS 9\.12\.'

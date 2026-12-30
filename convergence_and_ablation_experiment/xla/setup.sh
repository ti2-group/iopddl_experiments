#!/bin/bash
set -euo pipefail
if (( $# )); then wheel=$(realpath "$1"); fi
cd "$(dirname "$0")/../.."
if (( $# )); then bash setup-wheel.sh "$wheel"; fi
sha256sum --quiet -c .venv-cpu/solvers.sha256
.venv-cpu/bin/jax-iopddl-contest --version | grep -E '^OR_TOOLS 9\.12\.'

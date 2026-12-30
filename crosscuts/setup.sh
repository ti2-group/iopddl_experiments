#!/bin/bash
# Both experiments consume the same installation and checksum manifest.
set -euo pipefail
if (( $# )); then wheel=$(realpath "$1"); fi
cd "$(dirname "$0")/../convergence_and_ablation_experiment/xla"
if (( $# )); then bash setup.sh "$wheel"; fi
sha256sum --quiet -c build.sha256
.venv/bin/jax-iopddl-contest --version | grep -E '^OR_TOOLS 9\.12\.'

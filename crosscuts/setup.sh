#!/bin/bash
set -euo pipefail
exec bash "$(dirname "$0")/../convergence_and_ablation_experiment/xla/setup.sh" "$@"

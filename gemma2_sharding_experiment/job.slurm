#!/usr/bin/env bash
set -euo pipefail
unset PYTHONPATH PYTHONHOME
ulimit -c 0
exec "$@"

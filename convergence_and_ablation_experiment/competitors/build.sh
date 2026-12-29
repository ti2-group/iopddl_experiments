#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
if (( $# == 0 )); then
    set -- morozov uppsala aoyama lens morozov_no_cutoff
fi
for method in "$@"; do
    cmake -S "src/$method" -B "build/$method" -DCMAKE_BUILD_TYPE=Release
    case "$method" in
        morozov|morozov_no_cutoff) targets=(main) ;;
        lens) targets=(iopddl convergence_validate) ;;
        *) targets=(iopddl) ;;
    esac
    cmake --build "build/$method" --parallel "${BUILD_JOBS:-8}" --target "${targets[@]}"
done

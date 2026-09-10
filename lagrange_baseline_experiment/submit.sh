#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p slurm raw status tmp results

archive=../solver/bin/iopddl.zip
binary=build/iopddl
expected_binary_sha256=a86571231aa4d0998d57fff6c708092578af911144c31a73c3b34c2079bf0bab

if [[ ! -f "$archive" ]]; then
  echo "Missing published solver archive: $archive" >&2
  exit 1
fi
command -v unzip >/dev/null || {
  echo "The unzip command is required to install the published solver binary." >&2
  exit 1
}

mkdir -p build
unzip -oq "$archive" -d build
chmod u+x "$binary"
actual_binary_sha256=$(sha256sum "$binary" | awk '{print $1}')
if [[ "$actual_binary_sha256" != "$expected_binary_sha256" ]]; then
  echo "Unexpected solver checksum: $actual_binary_sha256" >&2
  exit 1
fi

run_job=$(sbatch --parsable evaluate.slurm)
summary_job=$(sbatch --parsable --dependency="afterany:${run_job}" summarize.slurm)
echo "evaluate=${run_job}"
echo "summary=${summary_job}"

#!/bin/bash
#SBATCH --job-name=xla-seed-build
#SBATCH --partition=short,standard,long
#SBATCH --constraint=cpu8360y
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:40:00
#SBATCH --output=build-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
root=$PWD
previous=${XLA_BUILD:-"$root/build"}
previous=$(realpath "$previous")
pkg=xla/hlo/experimental/auto_sharding
package="$previous/xla/$pkg"
src="$package/seeded_problem.cc"
overlay="$package/BUILD.bazel"
mkdir -p bin
exec 9>"$previous/seeded-build.lock"
flock -n 9
# Use a private Bazel target. Leave the prior build file, source and binary intact.
test ! -e "$src" && test ! -L "$src" || exit 1
test ! -e "$overlay" && test ! -L "$overlay" || exit 1
printf '%s  %s\n' 0501cc209e8f1a84d14ea12f9ce566105e319847dd503e002bd0e7d993b09404 "$previous/upstream.cc" | sha256sum -c -
patch -o "bin/seeded_problem.cc.$SLURM_JOB_ID" "$previous/upstream.cc" < native.patch
python3 - "$package/BUILD" > "bin/BUILD.$SLURM_JOB_ID" <<'PY'
from pathlib import Path
import sys
build = Path(sys.argv[1]).read_text()
print(build)
for rule, name in [('cc_library', 'auto_sharding_solver'),
                   ('xla_cc_binary', 'iopddl_native_contest_600')]:
    start = build.index(rule + '(\n    name = "' + name + '"')
    target = build[start:build.index('\n)', start) + 2]
    print(target.replace('"auto_sharding_cpsat_for_problem.cc"', '"seeded_problem.cc"')
                .replace('"auto_sharding_solver"', '"seeded_solver"')
                .replace('":auto_sharding_solver"', '":seeded_solver"')
                .replace('"iopddl_native_contest_600"', '"seeded_contest"'))
PY
cp "bin/seeded_problem.cc.$SLURM_JOB_ID" "$src"
trap 'rm -f "$src" "$overlay"' EXIT
cp "bin/BUILD.$SLURM_JOB_ID" "$overlay"
cd "$previous/xla"
"$previous/tools/bazel" --output_user_root="$previous/bazel" build -c opt \
  --jobs="$SLURM_CPUS_PER_TASK" --local_ram_resources=60000 "//$pkg:seeded_contest"
printf '%s  %s\n' feb0e7a5b46abdc58e1e34ec7c96a61f8ac08d7ab9919a03c165580e5801b646 \
    bazel-xla/external/com_google_ortools/ortools/linear_solver/sat_interface.cc \
    f224d01604e983112be15c9f51d3e32afd7ccbc67715dbb38789aa6e950e7ab5 \
    "$pkg/contest_driver_600.cc" | sha256sum -c -
install -m 700 "bazel-bin/$pkg/seeded_contest" "$root/bin/seeded_contest"
cd "$root"
sha256sum bin/seeded_contest "$previous/upstream.cc" native.patch bin/*."$SLURM_JOB_ID" > build.sha256

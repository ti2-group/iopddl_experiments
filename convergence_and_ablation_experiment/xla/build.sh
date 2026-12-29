#!/bin/bash
# Build the prepared tree and install into the calling experiment's bin/.
set -euo pipefail
root=$PWD
build=$(realpath "${XLA_BUILD:-$root/build}")
pkg=xla/hlo/experimental/auto_sharding
exec 9>"$build/seeded-build.lock"
flock -n 9
sha256sum --quiet -c "$build/inputs.sha256"
cd "$build/xla"
"$build/tools/bazel" --output_user_root="$build/bazel" build -c opt "$@" "//$pkg:seeded_contest"
printf '%s  %s\n' feb0e7a5b46abdc58e1e34ec7c96a61f8ac08d7ab9919a03c165580e5801b646 \
    bazel-xla/external/com_google_ortools/ortools/linear_solver/sat_interface.cc | sha256sum -c -
mkdir -p "$root/bin"
install -m 755 "bazel-bin/$pkg/seeded_contest" "$root/bin/seeded_contest"
cd "$root"
{ sha256sum bin/seeded_contest; cat "$build/inputs.sha256"; } > build.sha256

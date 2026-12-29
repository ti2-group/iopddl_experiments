#!/bin/bash
# Prepare an isolated build from clean source trees. Never change the checkouts.
set -euo pipefail
xla=${1:?XLA git checkout}
header=${2:?path to the nlohmann single include json.hpp}
bazel=${3:?path to Bazel 7.7.0}
build=${XLA_BUILD:-"$PWD/build"}
pkg=xla/hlo/experimental/auto_sharding
printf '%s  %s\n' f98b7c9ed662e038318867a8249a064f590af4f5ef1537b85bce659a32dc1e34 "$header" | sha256sum -c -
mkdir "$build"
mkdir -p "$build/tools" "$build/xla"
install -m 755 "$bazel" "$build/tools/bazel"
git -C "$xla" archive 1975d22b488a0c4c68f4c65463a5f12591d79505 | tar -xf - -C "$build/xla"
package="$build/xla/$pkg"
cp "$package/auto_sharding_cpsat_for_problem.cc" "$build/upstream.cc"
printf '%s  %s\n' 0501cc209e8f1a84d14ea12f9ce566105e319847dd503e002bd0e7d993b09404 "$build/upstream.cc" | sha256sum -c -
cp "$header" "$package/contest_json.hpp"
cp contest_driver_600.cc "$package/"
cat >> "$package/BUILD" <<'BZL'

xla_cc_binary(
    name = "iopddl_native_contest_600",
    srcs = ["contest_driver_600.cc", "contest_json.hpp"],
    deps = [
        ":auto_sharding_solver",
        ":auto_sharding_strategy",
        ":iopddl_lib",
        "@com_google_absl//absl/time",
    ],
)
BZL
for patch_file in ortools-text-format.patch sat-observer.patch; do
    { printf '\n'; cat "$patch_file"; } >> "$build/xla/third_party/ortools/ortools.patch"
done

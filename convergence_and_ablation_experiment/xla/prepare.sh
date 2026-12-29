#!/bin/bash
# Prepare an isolated build from clean source trees. Never change the checkouts.
set -euo pipefail
xla=${1:?XLA git checkout}
header=${2:?path to the nlohmann single include json.hpp}
bazel=${3:?path to Bazel 7.7.0}
build=${XLA_BUILD:-"$PWD/build"}
here=$(cd "$(dirname "$0")" && pwd)
pkg=xla/hlo/experimental/auto_sharding
printf '%s  %s\n' f98b7c9ed662e038318867a8249a064f590af4f5ef1537b85bce659a32dc1e34 "$header" | sha256sum -c -
mkdir "$build"
build=$(realpath "$build")
mkdir -p "$build/tools" "$build/xla"
install -m 755 "$bazel" "$build/tools/bazel"
git -C "$xla" archive 1975d22b488a0c4c68f4c65463a5f12591d79505 | tar -xf - -C "$build/xla"
package="$build/xla/$pkg"
upstream="$package/auto_sharding_cpsat_for_problem.cc"
printf '%s  %s\n' 0501cc209e8f1a84d14ea12f9ce566105e319847dd503e002bd0e7d993b09404 "$upstream" | sha256sum -c -
cp "$header" "$package/contest_json.hpp"
cp "$here/contest_driver_600.cc" "$package/"
patch -F0 -o "$package/seeded_problem.cc" "$upstream" < "$here/native.patch"
ortools="$build/xla/third_party/ortools/ortools.patch"
for patch_file in ortools-text-format.patch sat-observer.patch; do
    { printf '\n'; cat "$here/$patch_file"; } >> "$ortools"
done
printf '%s  %s\n' \
    f224d01604e983112be15c9f51d3e32afd7ccbc67715dbb38789aa6e950e7ab5 "$package/contest_driver_600.cc" \
    9784b76f0cac787e028c02a6815a2eb5edec74d574203e33ac1f3271592836e0 "$package/seeded_problem.cc" \
    1b4a7421cecf51fcfbb7c564710a35623de177e94b85f856a03228d3ff3c6599 "$ortools" | sha256sum -c -

# Clone the solver target to keep the instrumentation local to this binary.
python3 - "$package/BUILD" <<'PY'
from pathlib import Path
import sys
path = Path(sys.argv[1])
text = path.read_text()
start = text.index('cc_library(\n    name = "auto_sharding_solver"')
rule = text[start:text.index('\n)', start) + 2]
rule = rule.replace('"auto_sharding_solver"', '"seeded_solver"')
rule = rule.replace('auto_sharding_cpsat_for_problem.cc', 'seeded_problem.cc')
with path.open('a') as f:
    print('\n' + rule, file=f)
PY
cat >> "$package/BUILD" <<'BUILD'

xla_cc_binary(
    name = "seeded_contest",
    srcs = ["contest_driver_600.cc", "contest_json.hpp"],
    deps = [
        ":seeded_solver",
        ":auto_sharding_strategy",
        ":iopddl_lib",
        "@com_google_absl//absl/time",
    ],
)
BUILD

# Check for changes between preparation, the build job and submission.
sha256sum "$upstream" "$package/"{BUILD,seeded_problem.cc,contest_driver_600.cc,contest_json.hpp} \
    "$ortools" "$here/"{native,ortools-text-format,sat-observer}.patch > "$build/inputs.sha256"

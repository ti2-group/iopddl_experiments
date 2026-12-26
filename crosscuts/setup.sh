#!/bin/bash
# Linux x86-64. Extract only the standalone CPU solver from the wheel.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p bin work
wheel=jax_iopddl-0.1.0rc8-cp312-cp312-manylinux_2_28_x86_64.whl
curl --fail --location --retry 3 "https://github.com/ti2-group/jax-iopddl/releases/download/v0.1.0-rc.8/$wheel" -o "work/$wheel"
echo "7f2edd7af8ee418d46f66c3ad179ed242dc8dd09afa73f7217d6df03009cf833  work/$wheel" | sha256sum -c -
unzip -p "work/$wheel" '*.data/scripts/iopddl' > bin/iopddl
echo "586d1c4fc634cbc3235d54c68ad6a74704204aeb8597ecd1fea2d706f72c3d4c  bin/iopddl" | sha256sum -c -
chmod +x bin/iopddl

# A prebuilt copy of the exact native convergence executable can be reused.
if [[ -n ${SEEDED_CONTEST:-} ]]; then
    echo "d7dac55ee294ede916360686b6d81f69815a80ac5e42ce6c92224a7d2d7fb827  $SEEDED_CONTEST" | sha256sum -c -
    install -m755 "$SEEDED_CONTEST" bin/seeded_contest
    exit 0
fi
root=$PWD
revision=1975d22b488a0c4c68f4c65463a5f12591d79505
pkg=xla/hlo/experimental/auto_sharding
mkdir work/xla
git -C "${XLA_SOURCE:?path to the OpenXLA checkout}" archive "$revision" | tar -xf - -C work/xla
src="work/xla/$pkg"
curl --fail --location --retry 3 https://raw.githubusercontent.com/scanhex/iopddl/6258e2c399a8cc4734d643caf7a71cccb1c68ea1/external/nlohmann_json/single_include/nlohmann/json.hpp -o "$src/contest_json.hpp"
echo "f98b7c9ed662e038318867a8249a064f590af4f5ef1537b85bce659a32dc1e34  $src/contest_json.hpp" | sha256sum -c -
echo "f224d01604e983112be15c9f51d3e32afd7ccbc67715dbb38789aa6e950e7ab5  xla/contest_driver_600.cc" | sha256sum -c -
cp xla/contest_driver_600.cc "$src/"
patch -F0 -o "$src/seeded_problem.cc" "$src/auto_sharding_cpsat_for_problem.cc" < xla/native.patch
echo "9784b76f0cac787e028c02a6815a2eb5edec74d574203e33ac1f3271592836e0  $src/seeded_problem.cc" | sha256sum -c -
for file in xla/ortools-text-format.patch xla/sat-observer.patch; do
    { printf '\n'; cat "$file"; } >> work/xla/third_party/ortools/ortools.patch
done
echo "1b4a7421cecf51fcfbb7c564710a35623de177e94b85f856a03228d3ff3c6599  work/xla/third_party/ortools/ortools.patch" | sha256sum -c -
# Clone the solver target to keep the instrumentation local to this binary.
python3 - "$src/BUILD" <<'PY'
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
cat >> "$src/BUILD" <<'BUILD'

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
cd work/xla
bazel build -c opt "//$pkg:seeded_contest"
echo "feb0e7a5b46abdc58e1e34ec7c96a61f8ac08d7ab9919a03c165580e5801b646  bazel-xla/external/com_google_ortools/ortools/linear_solver/sat_interface.cc" | sha256sum -c -
install -m755 "bazel-bin/$pkg/seeded_contest" "$root/bin/seeded_contest"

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
shared=../convergence_and_ablation_experiment/xla
header=work/json.hpp
curl --fail --location --retry 3 https://raw.githubusercontent.com/scanhex/iopddl/6258e2c399a8cc4734d643caf7a71cccb1c68ea1/external/nlohmann_json/single_include/nlohmann/json.hpp -o "$header"
export XLA_BUILD="$PWD/work/build"
bash "$shared/prepare.sh" "${XLA_SOURCE:?path to the OpenXLA checkout}" "$header" "$(command -v bazel)"
bash "$shared/build.sh"

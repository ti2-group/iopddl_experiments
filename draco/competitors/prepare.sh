#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
test ! -e src
source_dir=$(mktemp -d "$PWD/.src.XXXXXXXX")
trap 'rm -rf -- "$source_dir"' EXIT
while read -r method url revision; do
    git init -q "$source_dir/$method"
    git -C "$source_dir/$method" fetch -q --depth=1 "$url" "$revision"
    git -C "$source_dir/$method" checkout -q --detach FETCH_HEAD
    git -C "$source_dir/$method" submodule update --init --recursive
done <<'REVISIONS'
morozov https://github.com/scanhex/iopddl.git 6258e2c399a8cc4734d643caf7a71cccb1c68ea1
uppsala https://github.com/StephanSpengler/iopddl-submission.git 0ac198c9530c739104b6e6528044f37e0f3ff94b
aoyama https://github.com/kotamanegi/iopddl-solution.git 72fd33715470626315e94c7840eb796cafa5daa5
lens https://github.com/thustorage/iopddl.git 56425012754bdccfef9009d4b82f6d9b9a598cb6
REVISIONS
"${PYTHON:-python3}" instrument.py "$source_dir"
cp validate.cc "$source_dir/lens/convergence_validate.cc"
cat >> "$source_dir/lens/CMakeLists.txt" <<'CMAKE'

add_executable(convergence_validate convergence_validate.cc iopddl.cc)
target_link_libraries(convergence_validate absl::numeric absl::statusor absl::strings nlohmann_json::nlohmann_json)
CMAKE
cp -a "$source_dir/morozov" "$source_dir/morozov_no_cutoff"
"${PYTHON:-python3}" patch_morozov_cutoff.py "$source_dir/morozov_no_cutoff/solver.h"
mv -T -- "$source_dir" src

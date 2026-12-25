#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/wheel.env"
env_dir=$(realpath -m "$1")
wheelhouse=$(realpath -m "$2")
mkdir -p "$wheelhouse"
while read -r artifact digest; do
    zip="$wheelhouse/$artifact.zip"
    if [[ ! -f "$zip" ]]; then
        gh api "repos/ti2-group/jax-iopddl/actions/artifacts/$artifact/zip" > "$zip.tmp"
        mv "$zip.tmp" "$zip"
    fi
    printf '%s  %s\n' "$digest" "$zip" | sha256sum -c -
    unzip -o -j "$zip" '*.whl' -d "$wheelhouse"
done < "$here/wheel-artifacts.tsv"
if command -v uv >/dev/null; then
    uv venv --allow-existing --seed --python python3.12 "$env_dir"
else
    python3.12 -m venv "$env_dir"
fi
wheels=("$wheelhouse"/*.whl)
test "${#wheels[@]}" = 5
"$env_dir/bin/python" -m pip install -r "$here/requirements-runtime.txt"
"$env_dir/bin/python" -m pip install --no-deps --force-reinstall "${wheels[@]}"
"$env_dir/bin/python" -m pip check
"$env_dir/bin/python" -m pip freeze > "$env_dir/wheel-environment.txt"
plugin_dir=$("$env_dir/bin/python" -c 'from pathlib import Path; import sysconfig; print(Path(sysconfig.get_path("platlib")))')
printf '%s\n' "$WHEEL_COMMIT" > "$env_dir/wheel-source.txt"
(cd "$env_dir"; sha256sum "bin/iopddl" "${plugin_dir#"$env_dir"/}/jax_plugins/xla_cuda12/xla_cuda_plugin.so" > wheel-install.sha256)

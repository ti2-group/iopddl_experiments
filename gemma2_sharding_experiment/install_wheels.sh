#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/wheel.env"
env_dir=$(realpath -m "$1")
archives=$(realpath -m "${2:-$here/.wheel-archives}")
wheelhouse="$here/wheelhouse"
mkdir -p "$archives" "$wheelhouse"
while read -r artifact digest; do
    zip="$archives/$artifact.zip"
    if [[ ! -f "$zip" ]]; then
        gh api "repos/ti2-group/jax-iopddl/actions/artifacts/$artifact/zip" > "$zip.tmp"
        printf '%s  %s\n' "$digest" "$zip.tmp" | sha256sum -c -
        mv "$zip.tmp" "$zip"
    fi
    printf '%s  %s\n' "$digest" "$zip" | sha256sum -c -
    unzip -o -j "$zip" '*.whl' -d "$wheelhouse"
done < "$here/wheel-artifacts.tsv"
UV_PROJECT_ENVIRONMENT="$env_dir" uv sync --locked --project "$here/.." --only-group gemma2 --python 3.12
# Actions artifact ZIPs cannot be addressed as wheel sources in the public lock.
(cd "$here"; uv pip install --python "$env_dir/bin/python" --no-deps --require-hashes \
    --reinstall -r wheel-requirements.txt)
uv pip check --python "$env_dir/bin/python"
uv pip freeze --python "$env_dir/bin/python" > "$env_dir/wheel-environment.txt"
plugin_dir=$("$env_dir/bin/python" -c 'from pathlib import Path; import sysconfig; print(Path(sysconfig.get_path("platlib")))')
printf '%s\n' "$WHEEL_COMMIT" > "$env_dir/wheel-source.txt"
(cd "$env_dir"; sha256sum "bin/iopddl" "${plugin_dir#"$env_dir"/}/jax_plugins/xla_cuda12/xla_cuda_plugin.so" > wheel-install.sha256)

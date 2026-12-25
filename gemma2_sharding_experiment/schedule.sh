#!/usr/bin/env bash
# Submit the whole Ara experiment. Two-device replay is run separately on rubrecht.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
config=$(realpath "$1")
run=$(realpath -m "$2")
source "$config"
source "$here/wheel.env"
test -f "$CHECKPOINT/config.json"
test "$(cat "$WHEEL_ENV/wheel-source.txt")" = "$WHEEL_COMMIT"
test "$(cat "$REQUEST_TOOLS/request-source.txt")" = "$WHEEL_COMMIT"
mkdir -p "$run/slurm"
cpu=(--parsable -A "${SLURM_ACCOUNT:-inftheo}" -p b_fat -w "${SOLVE_NODE:-node137}"
     -N1 -n1 -c8 --hint=nomultithread --no-requeue --mem=256G)
gpu=(--parsable -A "${SLURM_ACCOUNT:-inftheo}" -p s_mgx1 --exclusive -N1 -n1 -c24
     --no-requeue --mem=340G -t 02:40:00)
submit() {
    local name=$1
    shift
    local file="$run/slurm/$name.id"
    if [[ ! -s $file ]]; then
        local id
        id=$(sbatch -J "gemma-$name" -o "$run/slurm/$name-%A_%a.log" "$@") || return
        printf '%s\n' "${id%%;*}" > "$file"
    fi
    cat "$file"
}
prepare=$(submit prepare "${cpu[@]}" -t 00:45:00 --array=0-2%1 "$here/ara.slurm" prepare "$config" "$run" "$here")
solve=$(submit solve "${cpu[@]}" -t 01:35:00 --array="0-119%${SOLVE_PARALLELISM:-2}" \
    --kill-on-invalid-dep=yes -d "afterok:$prepare" "$here/ara.slurm" solve "$config" "$run" "$here")
four=$(submit replay4 "${gpu[@]}" -w node292 --gres=gpu:v100:4 --array=0-39%1 \
    -d "afterany:$solve,afterok:$prepare" --kill-on-invalid-dep=yes "$here/ara.slurm" measure "$config" "$run" "$here" 4)
eight=$(submit replay8 "${gpu[@]}" -w node290 --gres=gpu:v100:8 --array=0-39%1 \
    -d "afterany:$solve,afterok:$prepare" --kill-on-invalid-dep=yes "$here/ara.slurm" measure "$config" "$run" "$here" 8)
printf 'Prepare %s\nSolve %s\nGPU replay 4 %s\nGPU replay 8 %s\n' "$prepare" "$solve" "$four" "$eight"

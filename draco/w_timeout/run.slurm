#!/bin/bash
#SBATCH --job-name=iopddl-w-timeout
#SBATCH --partition=short,long
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:14:00
#SBATCH --array=0-19%8
#SBATCH --output=slurm/%A_%a.log
set -euo pipefail
export OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
root=${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}
output=${IOPDDL_W_OUT:-"$root/output"}
cd "$output"
index=${SLURM_ARRAY_TASK_ID:-${1:?expected pair index}}
mapfile -t seeds < ../../lagrange_baseline_experiment/seeds.txt
mapfile -t methods < <(cut -f2 ../../lagrange_baseline_experiment/configs.tsv)
seed=${seeds[$((index % ${#seeds[@]}))]}
method=${methods[$((index / ${#seeds[@]}))]}
binary="$root/build/iopddl"
benchmark=${IOPDDL_W_BENCHMARK:-"$root/asplos-2025-iopddl-W.json"}
expected=a86571231aa4d0998d57fff6c708092578af911144c31a73c3b34c2079bf0bab
checksum=$(sha256sum "$binary")
[[ ${checksum%% *} == "$expected" ]]
budgets=(12 30)
if (( index % 2 )); then budgets=(30 12); fi
for budget in "${budgets[@]}"; do
    stem="raw/${method}-s${seed}-t${budget}"
    command=("$binary" -q -m "$method" -j 8 -t "$budget" -s "$seed" "$benchmark" 300)
    {
        printf 'method=%s seed=%s initial_timeout=%s total_timeout=300 host=%s\n' "$method" "$seed" "$budget" "$(hostname)"
        printf 'affinity=%s\n' "$(awk '/^Cpus_allowed_list:/{print $2}' /proc/self/status)"
        printf 'binary_sha256=%s\n' "$expected"
        printf 'command='
        printf '%q ' "${command[@]}"
        printf '\n'
    } > "$stem.log"
    status=0
    /usr/bin/time -v -o "$stem.time" timeout --signal=TERM --kill-after=30 345 "${command[@]}" >> "$stem.log" 2>&1 || status=$?
    printf '%s\n' "$status" > "$stem.status.tmp"
    mv "$stem.status.tmp" "$stem.status"
done

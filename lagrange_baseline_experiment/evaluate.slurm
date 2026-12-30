#!/bin/bash
#SBATCH --job-name=iopddl-paired
#SBATCH --partition=short,long
#SBATCH --exclusive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --hint=nomultithread
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:08:00
#SBATCH --array=0-499%48
#SBATCH --output=work/slurm/run-%A_%a.out
#SBATCH --error=work/slurm/run-%A_%a.err

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
mapfile -t configs < configs.tsv
mapfile -t instances < instances.tsv
mapfile -t seeds < seeds.txt

task_id=${SLURM_ARRAY_TASK_ID}
seed_count=${#seeds[@]}
instance_count=${#instances[@]}
config_index=$((task_id / (instance_count * seed_count)))
within_config=$((task_id % (instance_count * seed_count)))
instance_index=$((within_config / seed_count))
seed_index=$((within_config % seed_count))

IFS=$'\t' read -r config method <<< "${configs[$config_index]}"
IFS=$'\t' read -r instance timeout inner_timeout <<< "${instances[$instance_index]}"
seed=${seeds[$seed_index]}
[[ $inner_timeout == 12 ]] || { echo "Unexpected inner timeout for $instance" >&2; exit 1; }

export OMP_NUM_THREADS=8
export OMP_DYNAMIC=FALSE
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

benchmark_dir="${IOPDDL_BENCHMARK_DIR:-$PWD/../../benchmarks}"
benchmark="$benchmark_dir/asplos-2025-iopddl-${instance}.json"
binary="${IOPDDL_BINARY:?}"
sha256sum --quiet -c work/solver.sha256 || exit 1
cd work
out_dir="$PWD/raw/$config/$instance"
status_dir="$PWD/status/$config/$instance"
mkdir -p "$out_dir" "$status_dir" tmp slurm
log="$out_dir/seed-${seed}.log"
time_file="$out_dir/seed-${seed}.time"
status_file="$status_dir/seed-${seed}.status"
tmp_log="$PWD/tmp/${SLURM_ARRAY_JOB_ID}_${task_id}.log"
tmp_time="$PWD/tmp/${SLURM_ARRAY_JOB_ID}_${task_id}.time"
command=("$binary" -q -m "$method" -j 8 -t "$inner_timeout" -s "$seed"
         "$benchmark" "$timeout")

{
  echo "config=$config method=$method instance=$instance seed=$seed timeout=$timeout inner_timeout=$inner_timeout repair=0 exclusive=1"
  printf 'command='
  printf '%q ' "${command[@]}"
  printf '\n'
} > "$tmp_log"

if [[ ! -x "$binary" || ! -f "$benchmark" ]]; then
  echo "Missing binary or benchmark: $binary $benchmark" >> "$tmp_log"
  exit_code=2
  : > "$tmp_time"
else
  srun --ntasks=1 --exact --mem=0 --cpu-bind=cores -c 8 /usr/bin/time -v -o "$tmp_time" timeout --signal=TERM --kill-after=30 \
    "$((timeout + 45))" "${command[@]}" >> "$tmp_log" 2>&1
  exit_code=$?
fi

cp -p "$tmp_log" "$log"
cp -p "$tmp_time" "$time_file"
{
  echo "exit_code=$exit_code"
  echo "job_id=${SLURM_ARRAY_JOB_ID}_${task_id}"
  echo "array_task_id=$task_id"
  echo "host=$(hostname)"
  echo "finished_utc=$(date -u +%FT%TZ)"
} > "$status_file"
exit "$exit_code"

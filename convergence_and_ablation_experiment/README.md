# Convergence, ablation, and contest solver runs

## Convergence and ablation

Run `bash setup-wheel.sh` from the repository root to install the
[combined CPU wheel](../README.md#requirements).
Use uncompressed JSON benchmarks in `../benchmarks` or set
`IOPDDL_BENCHMARK_DIR` to an absolute path. From the repository root run

```bash
sbatch convergence_and_ablation_experiment/convergence_and_ablation.sh
sbatch convergence_and_ablation_experiment/convergence_global_penalty.sh
```

Each array covers ten seeds on A–Y. Each Slurm task runs a single solver on eight
physical cores of an exclusive node with 32 GiB of RAM. Running either script under Bash
instead runs just the first seed. Both use the same installed `iopddl`
with `-w nodes` or `-w global`. Both read the [shared budget table](../lagrange_baseline_experiment/instances.tsv).
The initial inner timeout is 12 CPU seconds on every graph. W still has
a total budget of 300 seconds. New logs go into `work/s<seed>/` under this
directory. To parse them after both arrays finish, run

```bash
cd convergence_and_ablation_experiment
python3 parse_results.py work
python3 parse_global_results.py work
python3 parse_ablation.py work
```

Set `IOPDDL_INSTANCE` to a letter from A through Y to run a single instance.
The drivers enable `--trace-greedy` and save a final JSON assignment beside
each new log. The published logs use `s<seed>/<instance>_solver.out` and
`s<seed>/<instance>_global_solver.out`. The corresponding records are in
[convergence.json](convergence.json), [global_convergence.json](global_convergence.json)
and [ablation.json](ablation.json). Only node passes feed the greedy ablation.

The W trials used the rc11 wheel on exclusive CPU nodes with eight cores, 32 GiB and a
300-second total budget. All 20 final vectors were rescored on the original
integer graph. The [bound job](../lower_bounds/logs/W.log) uses the last
vector in the [best node log](s1457/W_solver.out). The [paired node/bundle
comparison](../lagrange_baseline_experiment/results/per_run.csv) uses its own runs.

The parsers read both the old inline iteration numbers and the new round
markers. For new logs, iteration is the active sweep when the incumbent
was printed. Archived cost records stay separate from the new ones.

## Contest solver runs on the CPU cluster

These experiments use the archived A–Y benchmark inputs and the same ten
seed labels as the paper. Keep the benchmarks outside this repository.
The [input checksums](xla/benchmarks.sha256) identify the zstd archives.

| Experiment | Reproduction | Results | Logs |
| --- | --- | --- | --- |
| Four contest submissions | [Competitor scripts](competitors/README.md) | [Per-run CSV](data/competitor_trials.csv) | [Morozov](data/competitor-morozov-logs.tar.gz), [Spengler and Grahn](data/competitor-uppsala-logs.tar.gz), [Aoyama](data/competitor-aoyama-logs.tar.gz), [LENS](data/competitor-lens-logs.tar.gz) |
| OpenXLA native and segment-tree | [OpenXLA scripts](xla/README.md) | [Per-run CSV](data/xla_trials.csv), [checkpoint summary](data/xla_comparison.csv) | [Native](data/xla-native-logs.tar.gz), [segment-tree](data/xla-segment-logs.tar.gz) |

The archive paths identify a solver, instance and seed. They contain full
process logs, including stderr where it was captured separately. The competitor
archives also include validated incumbent timestamps and costs. The OpenXLA
archives include observed strategy vectors and per-candidate validation.
Check the downloads with `(cd convergence_and_ablation_experiment/data && sha256sum -c SHA256SUMS)`.

The competitor clocks start around process launch. OpenXLA reports both its
solve clock and process elapsed time. Use like-for-like deadlines and timing
columns when comparing methods.

The organizers' competition results are in [iopddl_final_results.csv](../iopddl_final_results.csv).

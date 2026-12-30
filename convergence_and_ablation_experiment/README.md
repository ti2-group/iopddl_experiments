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

Each array covers ten seeds on A–Y. Running either script under Bash
instead runs just the first seed. Both use the same installed `iopddl`
with `-w nodes` or `-w global`. The W instance retains the historical
30-second inner timeout. New logs go into `work/s<seed>/` under this
directory. To parse them after both arrays finish, run

```bash
cd convergence_and_ablation_experiment
python3 parse_results.py work
python3 parse_global_results.py work
```

The parsers read both the old inline iteration numbers and the new round
markers. For new logs, iteration is the active sweep when the incumbent
was printed. Archived cost records stay separate from the new ones.

## Contest solver runs on Draco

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

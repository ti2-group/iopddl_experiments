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

Set `IOPDDL_INSTANCE=W` to rerun only W. The drivers enable
`--trace-greedy` and save a final JSON assignment beside each log.
For W, the node and global convergence traces come from fresh rc11 runs.
[W_convergence.csv](data/W_convergence.csv) lists final integer objectives,
times to best, vector and pass counts, and SHA-256 digests for both methods.
The rc11 executable SHA-256 is
`38dbcefc1a3efef084e19ca8b2a6c2066c83eeb86459fd7c67411c779bf87f7c`.
Each of the 20 W jobs ran on Draco with eight CPUs, 32 GiB and seed and
mode recorded in the CSV. The ten node logs contain 269 greedy passes.
The ten global logs contain 259. Only the node passes feed the greedy
ablation. All 20 final vectors were rescored on the original integer graph.
Seed 9876 supplied the lowest node cost, 12,404,132,334,145. Its last
vector is the new W plan used by the [bound job](../lower_bounds/logs/W.log).

The paired node/bundle cost comparison uses the [separate, paired 12-second
logs](../lagrange_baseline_experiment/results/W_trials.csv). Those runs used
quiet mode and cannot provide assignment vectors or per-pass greedy timings.
The other 24 graphs retain their earlier recorded sweeps.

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

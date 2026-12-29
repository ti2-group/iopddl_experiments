# Convergence, ablation, and contest solver runs

## Convergence and ablation

Run the following commands from the repository root.

These experiments use ten seeds per instance. To run the node-specific penalty experiments:

```bash
bash convergence_and_ablation_experiment/convergence_and_ablation.sh
```

To run the global-penalty comparison:

```bash
bash convergence_and_ablation_experiment/convergence_global_penalty.sh
```

The directory includes solver logs, parsing scripts, and parsed data.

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

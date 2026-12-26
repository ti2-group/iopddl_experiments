# Contest solver runs on Draco

These experiments use the archived A–Y benchmark inputs and the same ten
seed labels as the paper. Keep the benchmarks outside this repository.
The [input checksums](xla/benchmarks.sha256) identify the zstd archives.

| Experiment | Reproduction | Results | Logs |
| --- | --- | --- | --- |
| Four contest submissions | [Competitor scripts](competitors/README.md) | [Per-run CSV](data/competitor_trials.csv) | [Morozov](data/competitor-morozov-logs.tar.gz), [Spengler and Grahn](data/competitor-uppsala-logs.tar.gz), [Aoyama](data/competitor-aoyama-logs.tar.gz), [LENS](data/competitor-lens-logs.tar.gz) |
| OpenXLA native and segment-tree | [OpenXLA scripts](xla/README.md) | [Per-run CSV](data/xla_trials.csv), [checkpoint summary](data/xla_comparison.csv) | [Native](data/xla-native-logs.tar.gz), [segment-tree](data/xla-segment-logs.tar.gz) |
| Published IOPDDL on W at 12 and 30 seconds | [Paired reproduction](w_timeout/README.md) | [Per-seed CSV](data/w_timeout_pairs.csv), [summary](data/w_timeout_summary.txt) | [Both methods and timeouts](data/w-timeout-logs.tar.gz) |

The archive paths identify a solver, instance and seed. They contain full
process logs, including stderr where it was captured separately. The competitor
archives also include validated incumbent timestamps and costs. The OpenXLA
archives include observed strategy vectors and per-candidate validation.
Check the downloads with `(cd draco/data && sha256sum -c SHA256SUMS)`.

The competitor and W clocks start around process launch. OpenXLA reports both
its solve clock and process elapsed time. The archived W logs use the published
solver's incumbent reporting clock. Use like-for-like deadlines and timing
columns when comparing methods.

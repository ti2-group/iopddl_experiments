# Synchronous all-gathers on eight V100 GPUs

Only the XLA compilation flag `--xla_gpu_disable_async_collectives=ALLGATHER` changes in the matched comparison. The input sharding assignment, cost profile, kernel tuning cache, V100 mesh, preallocation fraction and synchronized Cornelis PSM2 plugin are fixed within each pair. The compiler can change the schedule and combine operations differently. Each timing is the median of five synchronized training steps after two warmups. The numbers measure the whole training step, including any lost overlap.

## Same-plan timings

| Plan | JAX pool | Async gather starts by default | Default (s) | Synchronous (s) | Change |
|---|---:|---:|---:|---:|---:|
| IOPDDL | 90% | 0 | 1.0043 | 1.0064 | +0.21% |
| CP-SAT seed 2, 10 min | 90% | 25 | 4.4717 | 4.4871 | +0.34% |
| CP-SAT seed 2, 30 min | 90% | 1 | 2.6106 | 2.5998 | -0.41% |
| CP-SAT seed 3, 5 min | 87% | 117 | 6.7332 | 6.7793 | +0.69% |
| CP-SAT seed 3, 10 min | 90% | 95 | 4.0818 | 4.0948 | +0.32% |
| CP-SAT seed 3, 15 min | 90% | 1 | 2.9966 | 3.0111 | +0.48% |

The recorded loss and gradient norms were identical within each pair. The median change across the six paired layouts was +0.33%, ranging from -0.41% to +0.69%. Each layout contributes once. The sample is small and run order was not randomized. Differences of a few milliseconds can reflect run-to-run variation. The IOPDDL control already had zero asynchronous gather starts. Counts are static HLO occurrences, before multiplying by loop iterations.

## Memory-limited layouts

| CP-SAT plan | Default GiB | Synchronous GiB | Synchronous step |
|---|---:|---:|---:|
| CP-SAT seed 1, 5 min | 25.988 | 13.631 | Compiled only |
| CP-SAT seed 1, 10 min | 30.184 | 13.612 | Compiled only |
| CP-SAT seed 1, 15 min | 30.794 | 13.625 | 12.107 s |
| CP-SAT seed 1, 30 min | 18.629 | 13.608 | Compiled only |
| CP-SAT seed 1, 60 min | 30.064 | 26.335 | Above cap |
| CP-SAT seed 3, 60 min | 14.239 | 14.238 | Above cap |

No default GPU time exists for these six plans. The 12.107-second seed 1 diagnostic used 87% preallocation and is excluded from the default-schedule swarms. It demonstrates feasibility rather than a slowdown ratio. Its trace is discussed in the [findings](FINDINGS.md).

[Raw timings, training metrics, memory and assignment hashes](schedule.json) include the additional compile-only controls. The modes gather, memory, serial and lhs respectively disable asynchronous all-gathers, explicitly disable latency hiding, disable all asynchronous collectives and latency hiding, and enable latency hiding with a parallel collective overlap limit of one.

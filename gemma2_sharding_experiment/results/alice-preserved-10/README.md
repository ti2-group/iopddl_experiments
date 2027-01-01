# Alice on V100s with preserved sharding · ten seeds

[Study findings](../alice-mixed/FINDINGS.md) · [Compiler fix and original assignments](../alice-preserved/README.md) · [Interactive paired plot](alice-swarm.html) · [Vector PDF](alice-swarm.pdf)

All 140 searches finished on the same seven priced graphs. Of 420 requested checkpoints, 416 have measurements from 227 distinct replayed assignments. The plot displays 313 checkpoint records. It omits 107 repetitions after CP-SAT had already proved optimality. [All records](alice.csv) retain the full budget grid and the display flag. [Replay evidence](evidence.json) contains five samples per measured layout, training metrics or generated IDs, and executable and kernel-cache hashes.

## Results by solver

Medians across seeds in seconds, using the IOPDDL 5-minute budget and CP-SAT 60-minute cutoff. An early optimum is carried forward for this summary. The 60-minute column does not imply the solver ran for the full hour. The graph normalization constant is removed once. Times include a synchronized training step or an entire 32-token greedy generation. Compilation, placement and loading are outside the timer.

| GPUs | Workload | IOPDDL objective | IOPDDL GPU | CP-SAT objective | CP-SAT GPU |
|---:|---|---:|---:|---:|---:|
| 4 | SFT | 1.452 | 1.511 | 1.452 | 1.511 |
| 4 | 512 tokens | 3.539 | 3.324 | 3.539 | 3.320 |
| 4 | 2,048 tokens | 5.558 | 5.380 | 5.558 | 5.381 |
| 8 | SFT | 1.033 | 1.001 | 1.937 | 2.414 |
| 8 | 512 tokens | 2.300 | 2.218 | 2.300 | 2.301 |
| 8 | 2,048 tokens | 3.696 | 3.671 | 3.696 | 3.669 |
| 8 | 8,160 tokens | 9.522 | 8.698 | 9.538 | 8.756 |

[Results at every budget](budgets.csv) include the number actually timed, distinct measured layouts, timing errors, and counts using synchronous gathers. Small differences between separately chosen plans can reflect run variation. Check generated token agreement before treating two inference results as equivalent.

## Objective and measured GPU time

![Paired objective and GPU timings](alice-swarm.png)

Each open marker is a solver objective. The corresponding filled marker immediately to the right is measured GPU time for that seed. A ring marks alternative preallocation. Each panel omits later pairs once all seeds have reached optimality. A smaller point count can also mean some seeds terminated early. Select a point in the downloaded HTML to compare its two values.

## Deduplication and error across distinct plans

Within a workload and priced graph, identical strategy vectors reuse one timing across seeds, solvers and cutoffs. The identity also includes the profile, model code and reference data. Distinct layouts can tie on the objective. Per-solver totals can overlap if the same layout occurred under both solvers. Percentage errors use the measured time as denominator. Each layout contributes once per solver here.

| GPUs | Workload | Solver | Distinct timed | Median absolute error | Worst absolute error |
|---:|---|---|---:|---:|---:|
| 4 | SFT | IOPDDL | 1 | 3.94% | 3.94% |
| 4 | SFT | CP-SAT | 26 | 5.44% | 16.23% |
| 4 | 512 tokens | IOPDDL | 1 | 6.48% | 6.48% |
| 4 | 512 tokens | CP-SAT | 10 | 6.61% | 6.76% |
| 4 | 2,048 tokens | IOPDDL | 2 | 3.26% | 3.31% |
| 4 | 2,048 tokens | CP-SAT | 10 | 3.28% | 3.42% |
| 8 | SFT | IOPDDL | 1 | 3.23% | 3.23% |
| 8 | SFT | CP-SAT | 46 | 19.30% | 37.14% |
| 8 | 512 tokens | IOPDDL | 2 | 3.72% | 3.76% |
| 8 | 512 tokens | CP-SAT | 31 | 2.89% | 4.33% |
| 8 | 2,048 tokens | IOPDDL | 2 | 0.87% | 1.08% |
| 8 | 2,048 tokens | CP-SAT | 50 | 2.30% | 18.03% |
| 8 | 8,160 tokens | IOPDDL | 7 | 9.49% | 9.57% |
| 8 | 8,160 tokens | CP-SAT | 38 | 8.16% | 10.4% |

## Reference-token agreement at final budgets

An exact match requires all 32 positions to equal the A6000 reference. Different sharding and floating-point reduction orders can affect greedy generation. The experiment does not isolate a cause for each divergence.

| GPUs | Workload | Solver | Matching seeds | Matching distinct layouts |
|---:|---|---|---:|---:|
| 4 | 512 tokens | IOPDDL | 10/10 | 1/1 |
| 4 | 512 tokens | CP-SAT | 10/10 | 10/10 |
| 4 | 2,048 tokens | IOPDDL | 10/10 | 2/2 |
| 4 | 2,048 tokens | CP-SAT | 10/10 | 10/10 |
| 8 | 512 tokens | IOPDDL | 10/10 | 2/2 |
| 8 | 512 tokens | CP-SAT | 8/10 | 8/10 |
| 8 | 2,048 tokens | IOPDDL | 0/10 | 0/2 |
| 8 | 2,048 tokens | CP-SAT | 2/10 | 2/10 |
| 8 | 8,160 tokens | IOPDDL | 2/10 | 1/7 |
| 8 | 8,160 tokens | CP-SAT | 4/10 | 4/10 |

## Replay protocol and memory

Search and strict offline compilation used exclusive full-memory 48-core b_standard nodes. The four-GPU mesh used a single V100 host. The eight-GPU mesh used two hosts and eight processes with the synchronized Cornelis PSM2 plugin. Missing kernel configurations were tuned on V100s before offline rebuild. The GPU measurements deserialized the resulting executables. The shared K constraint was enabled for eight-GPU SFT only, using [build 17](https://github.com/ti2-group/jax-iopddl/commit/7eacd46). Other workloads retained their earlier prices and reused valid measurements from the pilot.

We retained the 14 GiB compiled cap. Synchronous all-gathers were a fallback when a default build exceeded it or an allocation failed. Alternative preallocation used 87%, 88% or 89% for memory-sensitive eight-GPU SFT workloads, including proactive selection from the compiled size. The fraction in the CSV is the actual measured setting. Counts of NCCL retries alone therefore cannot be compared directly to a uniform 90% baseline. [Resource and failure log](failures.json) records the affected layouts.

Of 231 distinct assignments, 227 have verified measurements. The default schedule exceeded 14 GiB for 28 assignments. Synchronous gathers rescued 24. Two NCCL allocation failures were recovered by adjusting preallocation, including one plan that also needed synchronous gathers. [Detailed causes and remaining exclusions](../alice-mixed/FINDINGS.md#8-ten-seed-follow-up) are recorded separately. The raw queue had marked seed 6 at 10 minutes failed before its manual 88% retry. Its verified five-sample record is in the published data.

The four-GPU 512-token IOPDDL trials share one layout. Ten CP-SAT seeds tied its objective but returned ten different strategy vectors. Across both solvers and all workloads the 420 rows represent 231 distinct assignments. Filtering the display after a proof of optimality is separate from deduplicating GPU work. In particular, two different assignments with equal cost are not evidence of identical generated programs.

[Parameter checks](parameter-check.csv) cover the 51 distinct eight-GPU SFT layouts. The large-replica columns count tensors of at least 10 MiB. [Buffer ranges](buffer-ranges.csv) summarize the ten largest groups by union of assigned addresses per excluded plan. Different groups can reuse storage. Do not sum those groups as if they were all live at the same time.

# Alice pilot with mixed K/N pricing

[Findings and open questions](FINDINGS.md) · [Timing traces](TRACES.md) · [Memory failures](MEMORY.md) · [Synchronous gather comparison](SCHEDULE.md)

The revised eight-GPU SFT pilot ran three IOPDDL and three CP-SAT searches. IOPDDL’s three seeds shared one layout and measured **1.004 seconds** against a **1.033-second** objective. The four-GPU IOPDDL median was 1.511 seconds, giving a 1.50× speedup. CP-SAT produced nine timed eight-GPU training plans across its five budgets. All nine objectives underestimated the measured time. The only 60-minute CP-SAT layout that fit took 2.372 seconds. Each of the other two exceeded the cap, so the 60-minute row is a single observation.

The [six matched scheduling tests](SCHEDULE.md) showed a median step-time increase of **0.33%** with synchronous all-gathers. Four additional plans cleared the memory check with that flag. Their diagnostic results stay separate from the main comparison.

The solver objective excludes only the graph-wide constant. No later correction has been applied. All timings are in seconds per request or training step. Each GPU value is the median of five synchronized samples. The solver summaries use the 5-minute IOPDDL budget and 60-minute CP-SAT checkpoint, with medians across the available seeds. The objective column includes all three seeds. GPU medians use only successful replays. The 60-minute long inference CP-SAT median uses two seeds.

The revised plot has 112 timed records across 66 distinct layouts, six training exclusions and eight unmeasured inference records. Only eight-GPU SFT was replanned. The remaining panels use the same search results in both plots. The preceding pilot’s GPU queue was paused during tuning and its incomplete records are marked U. Four 90% preallocation failures were recovered separately, three at 87% and one at 89%. Rings mark these adjusted replays. Synchronous-gather diagnostics are kept outside both plots.

## Results by solver

| GPUs | Workload | IOPDDL objective | IOPDDL GPU | CP-SAT objective | CP-SAT GPU |
|---:|---|---:|---:|---:|---:|
| 4 | SFT | 1.452 | 1.511 | 1.452 | 1.510 |
| 4 | 512 tokens | 3.539 | 3.324 | 3.539 | 3.316 |
| 4 | 2,048 tokens | 5.558 | 5.380 | 5.558 | 5.379 |
| 8 | SFT | 1.033 | 1.004 | 1.870 | 2.372 |
| 8 | 512 tokens | 2.300 | 2.216 | 2.300 | 2.303 |
| 8 | 2,048 tokens | 3.696 | 3.656 | 3.696 | — |
| 8 | 8,160 tokens | 9.522 | 8.696 | 9.522 | 8.704 |

## Eight-GPU SFT by search budget

Medians include only seeds with a measured step at that cutoff. Error is the median absolute percentage error relative to each measurement. Each solver used three seeds.

| Solver | Minutes | Prior objective | Prior GPU | Prior error | Timed | New objective | New GPU | New error | Timed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| IOPDDL | 5 | 1.033 | 1.003 | 3.0% | 3 | 1.033 | 1.004 | 2.9% | 3 |
| CP-SAT | 5 | — | — | — | 0 | 4.798 | 6.333 | 23.9% | 2 |
| CP-SAT | 10 | — | — | — | 0 | 3.352 | 4.277 | 21.4% | 2 |
| CP-SAT | 15 | — | — | — | 0 | 2.240 | 3.022 | 25.9% | 2 |
| CP-SAT | 30 | — | — | — | 0 | 1.982 | 2.641 | 25.0% | 2 |
| CP-SAT | 60 | — | — | — | 0 | 1.870 | 2.372 | 21.2% | 1 |

## Token agreement by distinct layout

Each replay generates exactly 32 greedy tokens. A match requires the same token at the same position as the A6000 reference.

| GPUs | Prompt | Solver | All 32 match | Layouts | Matching positions |
|---:|---|---|---:|---:|---:|
| 4 | 2,048 tokens | CP-SAT | 3 | 3 | 32 |
| 4 | 2,048 tokens | IOPDDL | 1 | 1 | 32 |
| 4 | 512 tokens | CP-SAT | 3 | 3 | 32 |
| 4 | 512 tokens | IOPDDL | 1 | 1 | 32 |
| 8 | 8,160 tokens | CP-SAT | 1 | 11 | 23–32 |
| 8 | 8,160 tokens | IOPDDL | 1 | 3 | 26–32 |
| 8 | 2,048 tokens | CP-SAT | 10 | 10 | 32 |
| 8 | 2,048 tokens | IOPDDL | 0 | 2 | 25 |
| 8 | 512 tokens | CP-SAT | 8 | 10 | 21–32 |
| 8 | 512 tokens | IOPDDL | 2 | 2 | 32 |

## Paired swarms

Each solver budget places GPU time immediately to the right of the objective. Open the HTML locally to inspect individual seeds. A missing timing is never replaced with an estimate.

![Latest pilot by workload and GPU count](alice-swarm.png)

[Interactive latest plot](alice-swarm.html) · [Latest PDF](alice-swarm.pdf) · [Previous interactive plot](prior/alice-swarm.html) · [Previous PDF](prior/alice-swarm.pdf)

## Evidence

- [Latest checkpoint records](alice.csv) and [measured samples and generated IDs](evidence.json)
- [Previous eight-GPU SFT records](prior-alice.csv) and [samples](prior-evidence.json)
- [Both price models evaluated on each SFT assignment](paired.csv). Each assignment was revalidated against both exports, checking strategy tables, memory and its original integer score.
- [Saved-layout calibration](PRICING.md) and [all 39 timed layouts](frozen.csv)

The hardware and prompts are fixed across variants. Different layouts may generate different tokens, and independent CP-SAT searches may produce different incumbents at the same seed. The report separates these comparisons from identical-assignment tests. Build 16 is available on the [compiler branch](https://github.com/ti2-group/jax-iopddl/commit/b52f00f), with [checksums](../../calibration/volta/SHA256SUMS.mixed) and [the SFT model](../../calibration/volta/sft-mixed-8.json).

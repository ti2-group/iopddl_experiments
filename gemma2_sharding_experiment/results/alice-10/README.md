# Alice V100 benchmark · ten seeds

The campaign ran 140 searches. All 420 cutoff records were checked against the solver results. 408 records have measured GPU times from 220 distinct replayed layouts. Exact repeats on the same priced graph share one measurement. Separate layouts with equal objectives retain separate measurements.

All times are seconds per request or SFT step. Each point uses the median of five synchronized slowest-rank measurements. Input placement, compilation, executable loading and output validation are outside the timer. The solver objective excludes only the graph-wide constant. No later price correction appears here.

[Checkpoint data](alice.csv) · [Timing samples and generated IDs](evidence.json) · [Decoded completions](GENERATIONS.md) · [Wheel checksums](SHA256SUMS) · [Long-prompt profiling](LONG.md)

## Medians across seeds

The table compares the 300-second IOPDDL budget and the 3,600-second CP-SAT cutoff. The swarms below include the intermediate CP-SAT checkpoints. A repeated incumbent contributes a point at each budget. A blank GPU entry indicates no successful replay.

| GPUs | Workload | IOPDDL objective | IOPDDL GPU | CP-SAT objective | CP-SAT GPU |
|---|---|---|---|---|---|
| 4 | SFT | 1.452 | 1.510 | 1.452 | 1.511 |
| 4 | 512 tokens | 6.552 | 3.322 | 6.552 | 3.322 |
| 4 | 2,048 tokens | 8.883 | 5.400 | 8.883 | 5.379 |
| 8 | SFT | 1.031 | 1.002 | 1.299 | 2.477 |
| 8 | 512 tokens | 2.514 | 2.254 | 2.514 | 2.254 |
| 8 | 2,048 tokens | 4.204 | 3.721 | 4.205 | 3.761 |
| 8 | 8,160 tokens | 11.785 | 11.460 | 11.805 | 10.844 |

## Solver objective and measured GPU time

![Paired solver objective and measured runtime swarms](alice-swarm.png)

[Vector PDF](alice-swarm.pdf) · [Interactive comparison](alice-swarm.html)

The GPU tick sits immediately to the right of the objective tick for each solver and budget. Both ticks use the same seed order. Download the HTML and hover over any seed to compare its two values. The pilot supplied seeds 1–3. The extension used seeds 4–10 with the same seven frozen graphs. A ring marks a replay with alternate preallocation. Missing observations are counted under the affected group.

- sft, 8 GPUs, cp_sat seed 2, 10 min. JAX preallocation was 87% to leave additional memory for NCCL.

## All search budgets

Each cell shows the median solver objective across all ten seeds followed by the median measured time across successful replays, in seconds. A parenthesized count indicates fewer than ten successful replays. In those groups the two medians use different subsets. The linked plot pairs individual seeds.

| GPUs | Workload | IOPDDL 5 min | CP-SAT 5 min | CP-SAT 10 min | CP-SAT 15 min | CP-SAT 30 min | CP-SAT 60 min |
|---|---|---|---|---|---|---|---|
| 4 | sft | 1.452 / 1.510 | 1.456 / 1.568 | 1.453 / 1.515 | 1.452 / 1.514 | 1.452 / 1.511 | 1.452 / 1.511 |
| 4 | inference-short | 6.552 / 3.322 | 6.552 / 3.322 | 6.552 / 3.322 | 6.552 / 3.322 | 6.552 / 3.322 | 6.552 / 3.322 |
| 4 | inference-medium | 8.883 / 5.400 | 8.883 / 5.379 | 8.883 / 5.379 | 8.883 / 5.379 | 8.883 / 5.379 | 8.883 / 5.379 |
| 8 | sft | 1.031 / 1.002 | 4.561 / 7.532 (4) | 3.094 / 7.389 (6) | 2.617 / 6.245 (8) | 2.127 / 3.879 | 1.299 / 2.477 |
| 8 | inference-short | 2.514 / 2.254 | 2.550 / 2.345 | 2.533 / 2.316 | 2.515 / 2.255 | 2.514 / 2.254 | 2.514 / 2.254 |
| 8 | inference-medium | 4.204 / 3.721 | 4.679 / 4.877 | 4.473 / 4.457 | 4.238 / 4.180 | 4.209 / 3.833 | 4.205 / 3.761 |
| 8 | inference-long | 11.785 / 11.460 | 12.650 / 12.321 | 12.348 / 11.796 | 12.273 / 11.684 | 12.152 / 11.013 | 11.805 / 10.844 |

## Greedy output stability

Each inference replay generated exactly 32 tokens. All ranks and all repeated requests agreed within each layout. Counts below use distinct replayed layouts, so repeated checkpoints do not inflate agreement. The A6000 comparison uses the reference for that exact prompt hash.

| GPUs | Input tokens | Layouts | Exact matches | Distinct outputs | First mismatch positions (1-based) |
|---|---|---|---|---|---|
| 4 | 512 | 11 | 11 | 1 | — |
| 4 | 2048 | 12 | 12 | 1 | — |
| 8 | 512 | 34 | 31 | 2 | 1 |
| 8 | 2048 | 49 | 48 | 2 | 9 |
| 8 | 8160 | 45 | 2 | 7 | 2, 24, 27 |

## Calibration study

The [separate cost study](../../calibration/volta/README.md) uses saved layouts to evaluate revised compiler prices. The plot above retains the solver objective that was available during each search.

## Reproduction notes

The standard runs used exact crosscuts, eight solver workers, a 14 GiB memory cap per GPU, 90% BFC preallocation, the default XLA scheduler and synchronized Cornelis PSM2. Each host supplied four V100-SXM2-16GB GPUs, with one process per GPU. CPU solves and strict offline builds used exclusive 48-CPU b_standard nodes with all RAM. GPU tuning populated missing kernel configurations before the strict CPU build. Measured runs deserialized the CPU-built executable.

Search timing is measured on the native solver clock. CP-SAT records the best graph-validated incumbent available at 300, 600, 900, 1,800 and 3,600 seconds. Early optimal solutions carry forward. The solver status column describes the completed search. Two interrupted SFT searches and one interrupted medium-prompt search were restarted with their original seeds. Four superseded preliminary layouts are excluded. For ties, the assignment retained by the wheel determines the recorded layout.

The first exports used the staged Volta compiler while the rc12 wheels were being built. Re-exporting with rc12 reproduced all seven graph digests, native request digests, crosscut lists and normalization constants. Solves, strict compilation and GPU measurements used the rc12 wheel set. See the [experiment instructions](https://github.com/ti2-group/iopddl_experiments/blob/codex/alice-v100-benchmarks/gemma2_sharding_experiment/README.md) for the frozen fixtures, models and commands.

## Unmeasured records

- sft, 8 GPUs, cp_sat seed 3, 300 s, compiled to 22.02 GiB per GPU against a 14 GiB cap. The solver estimated 13.68 GiB.
- sft, 8 GPUs, cp_sat seed 5, 300 s, compiled to 24.59 GiB per GPU against a 14 GiB cap. The solver estimated 13.57 GiB.
- sft, 8 GPUs, cp_sat seed 5, 600 s, compiled to 21.97 GiB per GPU against a 14 GiB cap. The solver estimated 12.58 GiB.
- sft, 8 GPUs, cp_sat seed 5, 900 s, compiled to 21.61 GiB per GPU against a 14 GiB cap. The solver estimated 12.26 GiB.
- sft, 8 GPUs, cp_sat seed 7, 300 s, compiled to 20.38 GiB per GPU against a 14 GiB cap. The solver estimated 11.38 GiB.
- sft, 8 GPUs, cp_sat seed 7, 600 s, compiled to 16.51 GiB per GPU against a 14 GiB cap. The solver estimated 11.66 GiB.
- sft, 8 GPUs, cp_sat seed 8, 300 s, compiled to 28.23 GiB per GPU against a 14 GiB cap. The solver estimated 8.45 GiB.
- sft, 8 GPUs, cp_sat seed 9, 300 s, compiled to 19.49 GiB per GPU against a 14 GiB cap. The solver estimated 11.29 GiB.
- sft, 8 GPUs, cp_sat seed 9, 600 s, compiled to 19.86 GiB per GPU against a 14 GiB cap. The solver estimated 10.63 GiB.
- sft, 8 GPUs, cp_sat seed 9, 900 s, compiled to 19.69 GiB per GPU against a 14 GiB cap. The solver estimated 10.38 GiB.
- sft, 8 GPUs, cp_sat seed 10, 300 s, compiled to 18.19 GiB per GPU against a 14 GiB cap. The solver estimated 10.55 GiB.
- sft, 8 GPUs, cp_sat seed 10, 600 s, compiled to 16.54 GiB per GPU against a 14 GiB cap. The solver estimated 7.65 GiB.

# Alice V100 pilot · three seeds

The pilot ran 42 searches. All 126 cutoff records were checked against the solver results. 125 records have measured GPU times from 77 distinct replayed layouts. Exact repeats on the same priced graph share one measurement. Separate layouts with equal objectives retain separate measurements.

All times are seconds per request or SFT step. Each point uses the median of five synchronized slowest-rank measurements. Input placement, compilation, executable loading and output validation are outside the timer. The solver objective excludes only the graph-wide constant. No later price correction appears here.

[Checkpoint data](alice.csv) · [Timing samples and generated IDs](evidence.json) · [Decoded completions](GENERATIONS.md) · [Wheel checksums](SHA256SUMS)

## Medians across seeds

The table compares the 300-second IOPDDL budget and the 3,600-second CP-SAT cutoff. The swarms below include the intermediate CP-SAT checkpoints. A repeated incumbent contributes a point at each budget. A blank GPU entry indicates no successful replay.

| GPUs | Workload | IOPDDL objective | IOPDDL GPU | CP-SAT objective | CP-SAT GPU |
|---|---|---|---|---|---|
| 4 | SFT | 1.452 | 1.510 | 1.452 | 1.511 |
| 4 | 512 tokens | 6.552 | 3.322 | 6.552 | 3.321 |
| 4 | 2,048 tokens | 8.883 | 5.400 | 8.883 | 5.489 |
| 8 | SFT | 1.031 | 1.002 | 1.211 | 1.379 |
| 8 | 512 tokens | 2.514 | 2.254 | 2.514 | 2.255 |
| 8 | 2,048 tokens | 4.204 | 3.721 | 4.204 | 3.732 |
| 8 | 8,160 tokens | 11.785 | 11.460 | 11.790 | 10.828 |

## Solver objective and measured GPU time

![Combined swarms with solver objectives directly above measured GPU times](alice-swarm.png)

[Vector PDF](alice-swarm.pdf) · [Interactive comparison](alice-swarm.html)

Download the HTML and open it locally. Hover over a seed to highlight both values. Every solver and budget has two adjacent ticks, with the objective on the left and GPU time on the right. The seed order is the same on both ticks.

The ring marks the 10-minute eight-GPU SFT checkpoint for CP-SAT seed 2. Two standard attempts ran out of NCCL memory during initialization. Reducing the JAX preallocation from 90% to 87% let the same serialized executable run. Its measurement is included and flagged in the CSV. The five-minute seed 3 checkpoint has no GPU time because the compiled executable exceeded device capacity.

## Greedy output stability

Each inference replay generated exactly 32 tokens. All ranks and all repeated requests agreed within each layout. Counts below use distinct replayed layouts, so repeated checkpoints do not inflate agreement. The A6000 comparison uses the reference for that exact prompt hash.

| GPUs | Input tokens | Layouts | Exact matches | Distinct outputs | First mismatch positions (1-based) |
|---|---|---|---|---|---|
| 4 | 512 | 4 | 4 | 1 | — |
| 4 | 2048 | 5 | 5 | 1 | — |
| 8 | 512 | 12 | 12 | 1 | — |
| 8 | 2048 | 16 | 15 | 2 | 9 |
| 8 | 8160 | 15 | 0 | 4 | 24, 27 |

## Reproduction notes

The standard runs used exact crosscuts, eight solver workers, a 14 GiB memory cap per GPU, 90% BFC preallocation, the default XLA scheduler and synchronized Cornelis PSM2. Each host supplied four V100-SXM2-16GB GPUs, with one process per GPU. CPU solves and strict offline builds used exclusive 48-CPU b_standard nodes with all RAM. GPU tuning populated missing kernel configurations before the strict CPU build. Measured runs deserialized the CPU-built executable.

Search timing is measured on the native solver clock. CP-SAT records the best graph-validated incumbent available at 300, 600, 900, 1,800 and 3,600 seconds. Early optimal solutions carry forward. The solver status column describes the completed search. Two interrupted SFT searches and one interrupted medium-prompt search were restarted with their original seeds. Four superseded preliminary layouts are excluded. For ties, the assignment retained by the wheel determines the recorded layout.

The first exports used the staged Volta compiler while the rc12 wheels were being built. Re-exporting with rc12 reproduced all seven graph digests, native request digests, crosscut lists and normalization constants. Solves, strict compilation and GPU measurements used the rc12 wheel set. See the [experiment instructions](https://github.com/ti2-group/iopddl_experiments/blob/codex/alice-v100-benchmarks/gemma2_sharding_experiment/README.md) for the frozen fixtures, models and commands.

## Unmeasured records

- sft, 8 GPUs, cp_sat seed 3, 300 s, compiled to 22.02 GiB per GPU against a 14 GiB cap. The solver estimated 13.68 GiB.

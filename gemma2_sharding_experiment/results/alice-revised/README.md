# Revised Alice pilot on four and eight V100 GPUs

The pilot uses seeds 1–3 for IOPDDL (300 seconds) and CP-SAT (5, 10, 15, 30 and 60 minutes). The four-GPU set covers 512 and 2,048 input tokens plus SFT. The eight-GPU set adds 8,160 tokens. Inference still uses the original attention dot and generates 32 greedy tokens. Repeated assignments reuse the same replay within a graph. Offline compilation uses strict tuning, and replays use the synchronized Cornelis PSM2 plugin and 90% preallocation. The measurements use five synchronized samples. The solver objective is reported with its normalization constant removed once.

## Memory exclusions

[Original memory breakdown](original-memory.csv) lists every excluded checkpoint from the ten-seed campaign. All 12 were eight-GPU CP-SAT SFT layouts. Six were at five minutes, four at ten minutes and two at fifteen minutes. The offline compiler calculated 16.51–28.23 GiB per GPU against a 14 GiB cap. The preflight check skipped GPU execution, so these rows have no measured time.

Temporary buffers alone exceeded 14 GiB in five cases. In seven more they exceeded the space left by inputs and outputs. The accounting is argument bytes plus temporary bytes plus output bytes minus aliases. Every excluded layout had zero alias bytes. These totals locate the excess in the compiled allocations. They cannot identify which individual fusion, collective or live range caused it. No retry or budget change is part of this pilot.

## SFT cost calibration

The seed 6 CP-SAT layout at 30 minutes requested different shardings for a wide projection and its low-rank adapter on the same activation. The compiled step gathered full BF16 weights of shape 4,608 × 36,864. On rank zero, 46 full-mesh gathers took 1.4785 seconds and 46 across-host paired gathers took 2.568 seconds. At 60 minutes those two large gather groups disappeared. Five fresh synchronized samples gave median step times of 7.499 and 2.418 seconds, respectively. The original measurements were 7.457 and 2.413 seconds. Individual kernel durations can overlap and include peer waits.

[Compiler build 15](https://github.com/ti2-group/jax-iopddl/commit/8a232ba) adds a cost between the two dot strategy choices before solving. The rates are the traced durations divided by 46 and by 339,738,624 output bytes. The two settings default to zero. This is a hardware-specific estimate of a propagation decision, and the 30-minute layout is a calibration example. Retrospective scores use the original assignments and GPU measurements. They are separate from newly optimized plans.

The shared-projection term alone brought seed 6 at 30 minutes to 6.801 seconds but pushed seed 1 at five minutes to 11.905 seconds against 7.976 measured. The training profile had scaled full-mesh all-to-all prices by 4.9 and then multiplied redistribution edges by 1.6. For example, 23 weight redistributions each used two 42,467,328-byte local transfers. Before the final edge multiplier the graph charged 70.95 ms per redistribution. For the revised profile, the full-mesh all-to-all coefficients use the synchronized network calibration divided by 1.6 so the graph charges the network rate once.

| Frozen SFT layouts | Count | Previous median absolute error | Revised median | Previous mean absolute error | Revised mean |
|---|---:|---:|---:|---:|---:|
| All timed layouts | 39 | 13.22% | 9.01% | 17.34% | 13.37% |
| CP-SAT through 15 minutes | 18 | 8.87% | 7.68% | 14.54% | 8.91% |
| Excluding seed 6 | 34 | 11.32% | 9.93% | 14.73% | 13.53% |

[Per-layout checks](saved-sft8.csv) use signed error relative to measured GPU time. The final model gives 6.605 seconds on seed 6 at 30 minutes, down from a 63.06% underestimate to 11.43%. It gives 8.472 seconds on seed 1 at five minutes, a 6.22% overestimate. Twenty of 39 layouts are within 10%. The largest remaining error is a 37.04% underestimate on seed 3 at 30 minutes. We compared candidates on these layouts, so the table is a retrospective check.

## Reproduction

Use the [build 15 checksums](../../calibration/volta/SHA256SUMS.revised) and set `ALICE_PRICE_PROFILE=volta-revised` for planning, compilation and replay. The pilot on four GPUs started on build 14 using the existing Volta profile. The additional build 15 pricing terms are disabled for four GPUs and all inference. The three eight-GPU inference graph hashes and saved-layout scores were identical across builds. [Graph identities](graphs.csv) include the normalized-objective offsets. The pilot uses separate queues with a common GPU lock, exclusive full-memory b_standard nodes for solving and offline compilation, and a single two-host step for each eight-GPU replay.

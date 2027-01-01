# Preserving the solver’s shared activation layouts

[Compiler fix](https://github.com/ti2-group/jax-iopddl/commit/7eacd46) · [Earlier findings](../alice-mixed/FINDINGS.md) · [Execution profile](../../calibration/volta/sft-preserved-8.json) · [Wheel checksums](../../calibration/volta/SHA256SUMS.preserved)

## What changed

The optimizer chose a split on the contraction dimension K for a large dot, but a reshape carrying that choice could disappear during the round trip through Shardy. The dot and its siblings then shared the same activation layout, which could force a large cross-host gather of the weight.

Build 17 adds the execution option `XLA_AUTO_SHARDING_PRESERVE_SHARED_K`. It snapshots which rank-three activations feed multiple dots before changing any operands. For a selected all-reduce dot with a matrix weight, no batch dimensions and matching split K on both inputs, the compiler adds an explicit per-use sharding constraint to each operand. Other consumers retain their own choices. This leaves the graph, objectives and candidate strategies unchanged. The option defaults to zero in the compiler. `ALICE_PRICE_PROFILE=volta-preserved` enables it for eight-GPU SFT only.

The offline regression [check_shared_contraction.py](https://github.com/ti2-group/jax-iopddl/blob/7eacd46/tests/check_shared_contraction.py) recreates the conflict on a small pair of projections. It verifies an equal serialized assignment with the option off and on, removal of the full-weight gather, restoration of the reduction and preservation of the narrow projection’s output.

## Exact saved-plan experiment

We recompiled all 16 distinct layouts from the [three-seed mixed pilot](../alice-mixed). These are the original assignment files, with no new search. The 15 CP-SAT checkpoints occupy 15 layouts, and the three IOPDDL seeds share one. The seed 1 15-minute CP-SAT plan is the primary comparison. A second compilation disables asynchronous all-gathers alone to match the earlier feasible replay. The XLA scheduler and JAX preallocation are separate controls. Every run uses the synchronized Cornelis PSM2 plugin.

All 69 affected MLP expansion dots now reach the partitioner with the selected [1, 4, 2] activation tiling. The resulting local multiplication contracts over 2,304 instead of 4,608 channels. The BF16 weight stays at [36,864, 2,304] per host, and the two partial outputs are reduced. The earlier compiled program gathered full [36,864, 4,608] weights 69 times in the microbatch loop. Two microbatches give 138 calls per step.

The default schedule still exceeds 14 GiB for some layouts. Preserving per-use constraints does not itself control temporary buffer lifetimes. The reported objective is always the score from the original solver assignment minus the normalization constant, with no corrections applied to it.

### Seed 1 at 15 minutes

| Build and schedule | Objective, s | Compiled GiB | Full-weight gathers per step | GPU median, s |
|---|---:|---:|---:|---:|
| Original default | 3.345 | 30.79 | 138 | Above cap |
| Preserved default | 3.345 | 28.38 | 0 | Above cap |
| Original synchronous gathers | 3.345 | 13.63 | 138 | 12.107 |
| Preserved synchronous gathers | 3.345 | 13.59 | 0 | 4.426 |

The identical assignment ran **2.74× faster** with the fix. Both measured arms used 87% preallocation and synchronous all-gathers. We retained the original graph and sharding choices. The two compiled programs require different kernels, so each used its own fully populated tuning cache. Five timed steps after two warmups agreed across all eight ranks. The recorded loss changed from 13.877368 to 13.874415 and gradient norm from 12.541770 to 12.569054. The measurements do not establish numerical equivalence or long-run training quality.

Rank-zero traces of a separate warmup show NCCL kernels dropping from 10.626 to 3.167 seconds. The 138 full-weight cross-host gathers had taken 7.672 seconds and disappeared. The improvement in measured time is 7.681 seconds. Other operations changed as well, including additional output reductions. The corrected step is still 1.081 seconds above the graph score, a 24.4% underestimate relative to GPU time. Only the original solver normalization constant is removed. No retrospective correction is applied.

[Partitioning evidence](lowering.json) records operand layouts before and after the Shardy round trip, and the dot and gather shapes after partitioning. Counts in that file are static occurrences in HLO. The loop executes twice. The original host split requested on the activation disappeared when a reshape was folded. With build 17 the use-specific constraint survives. The matching local dot shape occurs 69 times with both default and synchronous schedules.

## All three seeds

All 16 distinct saved assignments ran on the two-host mesh. Twelve fit under the default schedule. Seed 1 at 5, 10, 15 and 30 minutes still needed synchronous gathers. Both 60-minute exclusions now fit with the default schedule. The [comparison table](comparisons.csv) contains the original objectives, measured times, memory, preallocation and loss. A blank original time means there was no measured baseline at the indicated schedule.

| Solver | Seed | Minutes | Objective (s) | Before (s) | After (s) | Error | Schedule after |
|---|---:|---:|---:|---:|---:|---:|---|
| CP-SAT | 1 | 5 | 4.713 | — | 5.936 | -20.6% | sync |
| CP-SAT | 1 | 10 | 3.400 | — | 4.457 | -23.7% | sync |
| CP-SAT | 1 | 15 | 3.345 | 12.107 | 4.426 | -24.4% | sync |
| CP-SAT | 1 | 30 | 2.880 | — | 3.874 | -25.6% | sync |
| CP-SAT | 1 | 60 | 2.339 | — | 2.876 | -18.7% | default |
| IOPDDL | 1–3 | 5 | 1.033 | 1.004 | 1.001 | +3.2% | default |
| CP-SAT | 2 | 5 | 4.849 | 5.934 | 5.623 | -13.8% | default |
| CP-SAT | 2 | 10 | 3.329 | 4.472 | 4.205 | -20.8% | default |
| CP-SAT | 2 | 15 | 2.437 | 3.047 | 2.758 | -11.6% | default |
| CP-SAT | 2 | 30 | 2.008 | 2.611 | 2.159 | -7.0% | default |
| CP-SAT | 2 | 60 | 1.870 | 2.372 * | 1.980 | -5.5% | default |
| CP-SAT | 3 | 5 | 4.746 | 6.733 | 5.516 | -14.0% | default |
| CP-SAT | 3 | 10 | 3.376 | 4.082 | 3.720 | -9.3% | default |
| CP-SAT | 3 | 15 | 2.044 | 2.997 * | 2.644 | -22.7% | default |
| CP-SAT | 3 | 30 | 1.955 | 2.672 * | 2.389 | -18.1% | default |
| CP-SAT | 3 | 60 | 1.801 | — | 2.319 | -22.4% | default |

An asterisk marks a change in preallocation between runs. Across the nine CP-SAT layouts with default-schedule measurements in both builds, the median reduction in step time was 10.6%. Restricting the comparison to the six with matching preallocation gives 9.2%. On all 15 CP-SAT layouts the median absolute error remains 18.7%. All 15 were underestimates. Signed error is 100 × (objective / GPU time − 1).

The [compiled collective inventory](hlo.json) found no remaining cross-host BF16 weight gathers at or above 30 million output bytes on these layouts. The old seed 1 plans contained 138, 138, 138, 138 and 48 full expansion weight gathers respectively. Seed 2 had 44 query-weight gathers per step, and seed 3 had 46 output-weight gathers. Small and local collectives remain. The data do not establish that all possible layouts or other workloads preserve every requested sharding.

[Raw evidence](summary.json) includes assignment and tuning hashes, buffer accounting, the five synchronized timings, and training metrics. An increase in the number of reductions can accompany a lower communicated volume. For the primary plan, the final optimized program contains some combined reductions, so there is no requirement for 138 separate reduction kernels.

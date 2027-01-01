# Gemma on V100s — what the sharding model misses

**Follow-up.** The [build 17 investigation](../alice-preserved/README.md) tests explicit shared contraction constraints on the same saved assignments. This document preserves the evidence from the original build 16 pilot.
The specific shared-activation bug was reproduced on a small graph and fixed with explicit per-use constraints. All 16 original SFT layouts now have measured times. In seed 1 at 15 minutes, 138 full-weight gathers disappeared and the same assignment improved from 12.107 to 4.426 seconds. The default schedule still exceeds 14 GiB for four layouts. See the [complete comparison](../alice-preserved/README.md).

This is a running record of the Alice three-seed pilots and follow-up diagnostics. The central open question is how much of XLA’s final program we can predict when the solver chooses a layout. We can often price an individual operation accurately once its physical shape, group and execution count are known. Whether XLA emits that operation, and how long its buffers remain live, are much less predictable.

## How to read the evidence

- The solver objective is the integer graph score minus the graph-wide normalization constant, expressed in seconds. The solver itself is unchanged. No later correction is included in the plotted objectives.
- GPU time is the median of five synchronized slowest-rank samples after warmup. An SFT step includes two gradient accumulation microbatches. Inference generates 32 greedy tokens. Signed error is 100 × (objective / measured − 1). Negative values mean the solver underestimated time.
- The eight-GPU mesh has two hosts with four V100s each. All network runs use the synchronized Cornelis PSM2 plugin. Making an XLA all-gather synchronous is a separate scheduling choice. The plugin stays fixed in both arms of the scheduling comparison.
- Equal layouts on the same priced graph share one measurement. Repeated checkpoints are not independent samples. Tuning and offline compilation are outside the measured interval. The memory cap is 14 GiB per GPU. Unless marked otherwise, preallocation is 90%.
- A traced warmup is separate from the five measured steps. Rank-zero kernel durations may overlap and include peer waits. The cost attributed to a collective family is an estimate from varying its prices while holding the assignment fixed. A traced kernel is not necessarily in one-to-one correspondence with a graph edge.

## 1. Predicting which gathers survive partitioning remains open

**Observed.** The original eight-GPU CP-SAT seed 6 at 30 minutes requested different layouts on a large projection and a low-rank adapter using the same activation. The executable contained 46 full-mesh and 46 paired cross-host weight gathers taking 4.05 seconds in total. Pricing this interaction and recalibrating full-mesh all-to-all reduced the underestimate on that case from 63.1% to 11.4%.

The next failure involved weights split across both the contracting dimension K and output dimension N. On original seed 3 at 30 minutes, XLA kept the local output slice but gathered K. There were 92 paired gathers of BF16 weights shaped 1,152 × 36,864. Their kernels took 1.289 seconds. Similar patterns appeared in expanding and contracting MLP projections. The mixed model now prices the local N slice when a shared activation makes losing K more likely. [Compiler changes and calibration](PRICING.md) describe the two optional coefficients and their controls.

**Evidence against a universal correction.** On 39 saved timed layouts the mixed profile reduced median absolute error from 9.01% to 7.49% and mean error from 13.37% to 9.70%. On the nine newly timed CP-SAT SFT layouts, all nine estimates were low. The median absolute error on these nine assignments was 23.09% with the new prices and 22.03% with the prior prices. The IOPDDL control came within 3%. The coefficients were selected using the saved layouts, so the new pilot is the more informative generalization check. Excluding oversized layouts also selects a subset that can differ between models.

**Open.** The current rule cannot reliably resolve several consumers requesting incompatible layouts. Query, key, value and adapter projections can all share the same input. A cost depending only on the chosen weight sharding cannot distinguish these cases. Also, a local change to a strategy can alter the surrounding graph. We have no evidence that a global multiplier will fix these errors.

## 2. A small objective difference can conceal a different communication route

| Eight-GPU SFT, CP-SAT | Objective | Measured | Gather model | Gather trace | All-to-all model | All-to-all trace |
|---|---:|---:|---:|---:|---:|---:|
| Seed 2, 10 min | 3.329 | 4.472 | 1.316 | 1.625 | 0.513 | 1.395 |
| Seed 2, 30 min | 2.008 | 2.611 | 0.470 | 1.026 | 0.173 | 0.337 |
| Seed 3, 15 min | 2.044 | 2.997 | 0.538 | 1.384 | 0.166 | 0.271 |

For seed 3 at 15 minutes, the measured attention output weight gathers took 301 ms. The host-pair bandwidth and startup formula predicts 302 ms for the 46 actual transfers. For seed 2 at 30 minutes the 44 query-weight gathers took 284 ms against 289 ms for the physical shape. Yet the model misses much of the overall gather time. These two examples point to the choice and count of collectives as a source of error. They do not prove every transfer price is accurate.

Seed 2 at 10 minutes also spends 1.395 seconds in all-to-all. Of that, 230 cross-host calls on 9.44 MB tensors account for 492 ms. The graph sensitivity to all host-axis all-to-all prices combined is only 273 ms. [Detailed profiles and methodology](TRACES.md) also cover a separate 2,048-token inference mismatch.

## 3. The 12-second step exposes a plan-preservation bug

**Diagnosis.** The integration lost the solver-selected layout for a particular use of a shared activation. This is a plan-preservation bug in the auto-sharding to Shardy handoff. The timing underestimate is a consequence. The evidence does not establish a defect in Shardy itself or an incorrect numerical output.

[ReshardTensor](https://github.com/ti2-group/jax-iopddl/blob/b52f00f/integrations/modern_jax/overlays/xla/xla/hlo/experimental/auto_sharding/auto_sharding_util.cc#L1259-L1297) can attach the requested layout to a reshape that leaves the shape unchanged. Such an operation can disappear during canonicalization. The [optional constraint path](https://github.com/ti2-group/jax-iopddl/blob/b52f00f/integrations/modern_jax/overlays/xla/xla/hlo/experimental/auto_sharding/auto_sharding.cc#L2980-L3037) instead adds an explicit Sharding constraint for each operand of selected reduction dots. It was disabled in this pilot.

**Regression test to require.** Replay the same assignment with targeted per-use constraints. Check that the selected K split reaches the partitioner, count the full-weight gathers and output reductions, then verify peak memory, training metrics and step time. The [earlier pinning experiment](../../calibration/volta/pinned.csv) tested other plans and had mixed memory results. The [build 17 follow-up](../alice-preserved/README.md) verified that the 138 full-weight gathers disappear for the same assignment.

The new seed 1 at 15 minutes had a 3.345-second objective. With synchronous all-gathers the GPU median was 12.107 seconds. A separate profiling run reproduced it at 12.108 seconds. The default executable exceeded memory, so this is not a measurement of the slowdown caused by synchronization.

Before SPMD partitioning, 69 MLP expansion dots requested a two-way K split with the activation tiled four ways along the sequence. In the partitioned HLO, the BF16 weight expands from 36,864 × 2,304 to 36,864 × 4,608 for each of those dots. The 69 full-weight gathers occur twice per step, in both the default and gather-only compiled programs. In the timed diagnostic, the 138 paired cross-host gathers took **7.672 seconds**. Applying the previously measured paired rate to these physical shapes gives **7.704 seconds**. The entire graph's all-gather sensitivity is only **1.217 seconds**.

**Where the layout changes.** A separate pass-by-pass dump of the default compile shows the same pattern for all 69 dots. Immediately after auto-sharding, each activation passes through a shape-preserving reshape with tile counts [1, 4, 2] on [batch, sequence, K]. This puts the two-way host partition on K. After Shardy and before SPMD partitioning, each dot instead reads a shared convert with tile counts [2, 1, 4]. The two-way host partition is on batch. The original host split of the weight on K survives. The partitioner emits a full-K dot on each host to satisfy the output layout.

For example, the auto-sharding dump shows dot_general.2218 consuming reshape.13 and reshape.16. The same source activation also feeds a backward dot via reshape.2970 with tile counts [2, 1, 4]. In the post-Shardy dump, dot_general.5710 reads convert_element_type.7907 directly with that latter layout. In the partitioned HLO, dot.658 multiplies a [2, 32, 4608] activation by the [36864, 4608] result of all-gather.17. This isolates the loss of the per-use activation layout to the round trip through Shardy. It does not establish a general tie-breaking rule across different graphs. The result layout still permits a duplicated contraction. There is no evidence that the compiler compared measured runtimes.

The trace shows 10.626 seconds of NCCL kernels and 1.438 seconds of other GPU kernels, with 0.041 seconds of overlapping intervals. We can identify the dominant source of the gap without claiming that all 7.672 seconds were missing from the objective. Reliable pre-solve prediction of this rewrite remains open.

## 4. Time and memory use different notions of overlap

The planner adds communication costs and checks logical tensor intervals. XLA subsequently chooses a schedule and assigns buffers. A collective start can reserve its output long before its completion. This does not imply simultaneous transfers at full wire speed.

The main pilot used the default scheduler. The distinct latency-hiding scheduler was off. The default GPU schedule postprocessor can move asynchronous starts earlier and completions later. For seed 1 at 15 minutes, 70 large asynchronous gathers were outstanding at the same time. Their disjoint 162 MiB output buffers alone occupied 11.07 GiB. The model predicted 10.98 GiB for the entire plan, and the compiled requirement was 30.79 GiB.

| Same seed 1 layout, 15 minutes | Compiled GiB per GPU |
|---|---:|
| Default | 30.79 |
| Explicitly disable the latency-hiding scheduler | 30.79 |
| Enable it with overlap limit one | 14.44 |
| Disable asynchronous all-gathers only | 13.63 |
| Disable all asynchronous collectives and latency hiding | 13.63 |

Disabling asynchronous all-gathers brought seed 1 at 5, 10, 15 and 30 minutes below the cap. This isolated diagnostic preserves the chosen layout. In the [six matched timing comparisons](SCHEDULE.md), the median change in step time was +0.33% and every change was below 0.7% in magnitude. The recorded loss and gradient norms were identical within every pair. On this evidence synchronous gathers are a promising fallback for plans that fail the compiled cap. Their effect on other layouts and hardware remains untested.

## 5. Expanded weights may or may not remain live after fusion

**Known at planning time.** Local dimensions, dtype and direct data dependencies can reveal the size of an expanded tensor. For example, the exported graph for seed 1 at 60 minutes records a 324 MiB FP32 multiplication result and a logical interval of [3874, 3876). Its input is an INT8 weight shard. The graph already charges the expansion during that interval.

**Known after compilation.** XLA may fuse the conversion and scale multiplication, materialize an FP32 result for a matrix multiplication, reuse it for another consumer, or rematerialize it later. The same shape does not guarantee the same lifetime. In the synchronous-gather diagnostic for seed 1 at 60 minutes, an expanded FP32 result had uses separated by 9,510 scheduled instruction positions. Up to 15 matrices of 324 MiB each had overlapping definition-to-last-use intervals. The compiled footprint was still 26.34 GiB. The schedule and graph have different instruction spaces. The interval lengths illustrate different lifetimes and must not be interpreted as a numerical slowdown ratio.

For seed 3 at 60 minutes, 52 expanded matrices of 81 MiB each were live when a 2.20 GiB FP32 vocabulary conversion was scheduled. The plan was 244 MiB above the cap even with synchronous gathers.

**Open.** Reliable prediction of fusion boundaries, rematerialization and last use is unresolved. Keeping all expanded weights live in the planner would overcharge successful layouts. Adding the size of every conversion again would double count some storage. We have not changed the memory constraint on this evidence. A future test could compare selective recomputation with measured buffer lifetimes and include its runtime cost.

## 6. NCCL headroom is a separate problem

At default preallocation, six of the 15 revised CP-SAT SFT checkpoints exceeded the compiler cap. Four more failed allocating NCCL buffers. All four of the latter were recovered on the original executable, three at 87% and one at 89%. That leaves 6/15 compiled exclusions versus 12/50 in the earlier ten-seed campaign. Seed 1 accounts for five of the six exclusions, so these rates are sensitive to the small seed sample.

Reducing JAX preallocation frees space for NCCL. It also shrinks JAX's pool. Seed 3 at 30 minutes failed in NCCL at 90%, in JAX at 87%, and succeeded at 89%. [Buffer assignments and retry evidence](MEMORY.md) give the measured limits. The four adjusted measurements are marked separately in the plots.

## 7. Interpretation and reproducibility

Use [the pilot report](README.md) for per-solver results, the paired swarms and the measurements behind them. Check token equality as well as latency. Inference layouts with nearly identical objectives sometimes produced different greedy completions. A 32-token fixed length makes the work comparable but does not establish output equivalence.

The default-schedule pilot, alternative preallocations, synchronous-gather diagnostics, and retrospective repricing are recorded separately. No inferred communication or memory correction has been added to a measured runtime.

## 8. Ten-seed follow-up

The [completed ten-seed campaign](../alice-preserved-10/README.md) used the preserved shared K option for eight-GPU SFT. All 140 searches completed. Exact deduplication reduced 420 checkpoint records to 231 distinct assignments. Of those, 227 were measured, covering 416 records. The eight unfinished inference replays from the pilot were completed. The paired plot omits 107 repeated cutoffs after a proof of optimality. Medians at the final budgets include those optima once per seed.

Eight-GPU IOPDDL training measured 1.001 seconds, compared with 1.511 on four GPUs. All ten eight-GPU IOPDDL seeds shared one layout. Eight-GPU CP-SAT training at 60 minutes measured 2.414 seconds across ten seeds. Across 46 distinct timed eight-GPU CP-SAT training layouts the median absolute error was 19.30%. Preserving the shared K layout removed the original bug but did not solve general timing or memory prediction. The seed 8 five-minute executable, for example, still contains 44 large cross-host gathers of [36,864, 4,608] weights on a backward path. These differ from the 138 forward gathers investigated in section 3.

### What the solver counted

We matched 830 input weight and scale tensors by name for each of the 51 distinct eight-GPU training layouts, a total of 42,330 checks. Each selected local byte count and full-replication choice matched the compiled parameter. Each value was charged at the graph peak. The aggregate graph parameter bytes there were within 5.69 MiB of XLA argument bytes on every layout. The [per-layout audit](../alice-preserved-10/parameter-check.csv) compares both totals.

Large replicated parameters were solver choices. For example, seed 8 selected the 2.20 GiB full vocabulary embedding although a 0.275 GiB sharded alternative existed in the node's domain. Choosing that alternative might require other layout changes. The large gap is in the storage required beyond the input tensors. Both the original argument and a new local copy can coexist.

### Remaining exclusions

All four missing timings were five-minute CP-SAT SFT layouts on eight GPUs. Each exceeded the 14 GiB cap under both schedules. The final three columns break down the synchronous build in GiB. Separate CPU audit recompiles reproduced all four memory totals exactly. No aliases were reported.

| Seed | Predicted | Default | Sync | Arguments | Temporary | Output |
|---|---:|---:|---:|---:|---:|---:|
| 6 | 13.882 | 24.177 | 24.177 | 10.533 | 13.370 | 0.273 |
| 8 | 12.158 | 38.882 | 14.106 | 8.389 | 4.441 | 1.276 |
| 9 | 13.999 | 24.501 | 24.234 | 9.267 | 14.373 | 0.594 |
| 10 | 12.699 | 14.280 | 14.280 | 9.361 | 4.588 | 0.331 |

- **Seed 6.** The selected arguments include 23 replicated gate and 23 replicated up-projection weights. XLA creates 23 separate 162 MiB INT8 transposes for the loop, totaling 3.64 GiB. All temporary buffers fed to the loop occupy 4.55 GiB of distinct addresses. The vocabulary projection also gathers a 1.10 GiB BF16 matrix that feeds a 2.20 GiB FP32 conversion. The graph allowed only 3.35 GiB beyond parameters at its estimated peak.
- **Seed 8.** The full embedding is already an input. Additional transposes and copies occupy 1.48 GiB at loop entry. Gathered weights and expanded FP32 matrices need further buffers. Synchronous gathers remove most of the excess, but the result is still about 109 MiB too large.
- **Seed 9.** The inputs include 23 full gate weights. INT8 transposes again occupy 3.64 GiB at loop entry. Large FP32 scale multiplications and the vocabulary conversion appear in the compiler's temporary allocation. Temporary space by itself exceeds 14 GiB.
- **Seed 10.** The layout replicates 23 down-projection weights and 45 attention query weights. The gathered BF16 vocabulary matrix and its FP32 conversion need 3.30 GiB together, in addition to the incoming shard. Even after disabling asynchronous gathers, the plan exceeds the cap by about 287 MiB.

These examples distinguish argument replication, additional layout copies, widening conversions and collective output storage. The [allocation log](../alice-preserved-10/failures.json) and [buffer range audit](../alice-preserved-10/buffer-ranges.csv) describe assigned memory. Different operations can share addresses. The largest ranges are diagnostic evidence, not additive estimates of peak usage.

### Recoveries

Of 28 distinct layouts above the default cap, 24 fit and ran after disabling asynchronous all-gathers. Two NCCL allocation failures were recovered. Seed 3 at 15 minutes succeeded at 87% after failing at 90%. Seed 6 at 10 minutes needed synchronous gathers and succeeded at 88% after NCCL failed at 89%. Its measured step was 4.701 seconds. The 87% JAX pool would have been too small. Decreasing preallocation cannot resolve the four remaining compiled exclusions. The choice of preallocation was proactive for some layouts, so the ten-seed recovery rate is not a controlled comparison with the earlier uniform 90% sweep.

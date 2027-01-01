# Volta pricing checks on saved Alice layouts

The [build 17 shared contraction check](../../results/alice-preserved/README.md) uses `ALICE_PRICE_PROFILE=volta-preserved` to change the eight-GPU training lowering while keeping the mixed profile prices.

See the [mixed K/N pilot findings](../../results/alice-mixed/FINDINGS.md) for build 16, the remaining propagation and memory problems, and the isolated scheduler comparisons.

See the [revised SFT pilot](../../results/alice-revised) for build 15, shared projection costs, the all-to-all recalibration and the memory exclusion log. The tables below preserve the earlier build 14 checks.

The original experiment CSV and plots retain the score emitted at search time, minus only its normalization constant. This directory contains a separate retrospective evaluation of candidate prices. No new seeds were run for these checks.

## Accuracy across distinct measured layouts

| Workload | Layouts | Original median absolute error | Candidate median absolute error |
|---|---:|---:|---:|
| 4 GPUs, 512 tokens | 11 | 97.22% | 6.55% |
| 4 GPUs, 2,048 tokens | 12 | 65.11% | 3.45% |
| 4 GPUs, SFT | 30 | 4.29% | 4.29% |
| 8 GPUs, 512 tokens | 34 | 10.36% | 4.58% |
| 8 GPUs, 2,048 tokens | 49 | 4.67% | 2.88% |
| 8 GPUs, 8,160 tokens | 45 | 5.61% | 2.83% |
| 8 GPUs, SFT | 39 | 46.25% | 13.22% |

For eight-GPU CP-SAT training at 5, 10 and 15 minutes, median absolute error fell from 44.98% to 8.87% across the 18 checkpoints that fit. The other 12 exceeded the compiled memory cap. The early worst case still missed by 40.34%. Across all training checkpoints, the largest residual was seed 6 at 30 minutes. It took 7.46 seconds against a revised 2.75 seconds. The compiled program performs about 11.29 TFLOP per GPU and carries about 47 GB of logical cross-host gather payload in one direction. The layout model still misses some of those operations. For the long prompt, see the [two-solver trace comparison](../../results/alice-10/LONG.md).

## Reproducing the checks

Use the [layout-cost compiler branch](https://github.com/ti2-group/jax-iopddl/tree/ce670ed) and the [matching wheel checksums](SHA256SUMS). The package still uses the rc12 API. The CUDA 12 PJRT wheel has build number 14. Install the five wheels in an isolated environment with `setup-alice.sh`. Keep the original campaign environment for reproducing the plots.

Set `ALICE_PRICE_PROFILE=volta` for the CPU exporter, the offline compiler and the GPU launcher. Use a fresh run directory. The default `campaign` profile retains the original inputs. With the new profile, the four-GPU training prices are unchanged. Four-GPU inference uses [inference-4.json](inference-4.json), eight-GPU short and medium inference use [inference-8.json](inference-8.json), and 8,160 tokens use a [separate long calibration](inference-long-8.json). Eight-GPU SFT uses [sft-8.json](sft-8.json).

The graph, native request and executable must come from matching builds. On eight-GPU SFT the rebuilt compiler changed 24,922 edge cost tables even with the new options disabled. The strategy indices, node costs and memory tables were identical. The archived assignments were validated against both graphs before comparison. Do not copy graph hashes between assignments.

Use [map_assignment.py](map_assignment.py) with the old problem directory, new problem directory, old assignment and a new output file. It checks the original objective and peak, compares strategy domains and handles the eligible reshape canonicalizations. It rejects an infeasible result. New solves on new exports need no mapping.

## What changed

**Four-GPU decode.** On the 512-token control the old graph charged 5.628 s for decode. A GPU warmup trace measured 2.620 s. At 2,048 tokens the corresponding numbers were 5.606 and 2.712 s. The decode table lacked both 9,216 × 4,608 and 4,608 × 9,216 matrix shapes. For these projections the fallback separately charged the conversion, correction GEMV and INT8 product. The device actually fuses the INT8 product with scaled weight production. The old charge for the 9,216 × 4,608 projection was 1.052 ms. The two measured kernels took 0.280 and 0.205 ms. A difference of this size is repeated thousands of times.

We timed 86 physical kernel cases on each of eight V100 GPUs, with four warmups and 24 profiled calls per case. The [per-rank samples](kernel-samples-ns.json) and [median prices](kernel-ns.json) use nanoseconds per call. The calibrated attention keys include cache lengths 543, 2,079 and 8,191, corresponding to the original dot and 32 output tokens. The prices were measured with live autotuning to reflect the algorithm choices reused through the strict offline cache.

**Inference throughput.** The 4-GPU short and medium and 8-GPU short and medium candidates use a compute-time factor of 0.87, a memory roofline of 790 GB/s and a local collective factor of 0.57. The long workload uses 0.915, 650 GB/s and 0.85. These coefficients describe the profiled workload. The short and medium controls exposed a similar dequantization cost, while the long workload is sensitive to communication during prefill. The long model anchors full-mesh gather startup at a 64 KiB input using the mean of two synchronized measurements and the original bandwidth slope. The [snapshot check](check_prices.py) reconstructs each file from the original calibration and the kernel table.

**Eight-GPU prefill.** In the IOPDDL control a single-use reshape precedes a replicated matrix input. Shardy folds the extra identity reshape. The graph originally gathered across hosts first, then locally. The executable gathers locally first, then transfers a four-times-larger shard across hosts. The old graph charged 0.453 s for 184 host gathers. At the actual payload the same network coefficients predict 1.796 s, close to the 1.793 s summed NCCL kernel time. The new conditional constraint uses the existing replicated strategy on those eligible branches. The original IOPDDL control remapped 184 reshape choices and retained all 2,654 collective shape and group signatures in the offline lowering check.

**Eight-GPU training.** An input with partial replication may need an intermediate gather, an exchange and a final cross-host permutation. Charging only the initially freed mesh axis misses the enlarged transfer. The route option handles recognized divisible cases. A second issue arises when propagation changes a dot's contracting layout. Physical weight materialization and duplicated work can be much larger than the graph implies. The candidate uses a fitted 1.6 redistribution scale and 0.05 ns per local BF16 right-hand matrix byte when both contracting and output dimensions are tiled. These terms apply during graph construction. They do not model memory feasibility or every propagation rewrite.

The coefficients were chosen from pilot seeds 1–3 using a grid on graph cost components, then tested by exporting complete revised graphs and scoring the frozen strategy vectors. The calibration is workload-specific. Seed-level comparisons share layouts, and the same hardware and workload were used for fitting and checking. Later seeds are not an independent hardware validation.

**Execution experiment.** `ALICE_PRICE_PROFILE=volta-pinned` selects a separate [SFT input-constraint diagnostic](sft-pinned-8.json). It uses the partial-route price and forces the selected all-reduce dot inputs through Shardy. It excludes the split-matrix surcharge. One matched case exceeded 23 GiB per GPU. Keep this option out of standard comparisons.

## Results and limitations

[Per-layout validation](score-validation.csv) lists the original solver objective, the candidate objective on the corresponding frozen layout, and the original measured GPU time. [Graph identities](graphs.csv) record the old and new graph digests, normalization and model SHA-256. All seven domains were re-exported on exclusive CPU nodes. Inference assignments on eight GPUs use the canonical reshape mapping. The individual node remaps are counted in the validation table. For each assignment the new objective is computed directly from the exported integer graph, independently validated, and normalized once.

For the long prompt the final candidate scales node communication by 1.2 and redistribution costs by 0.7. The grid used pilot seeds 1–3 to trade off mean absolute percentage error and the fraction of misordered pairs. The resulting hardware-specific weights apply to every eligible operation at export. They do not modify the benchmark measurements. Across 45 distinct timed layouts, the original objective correctly ordered 696 of 805 pairs with a measured separation greater than 2% of the slower time. The candidate ordered 721 correctly. The layout with the smallest revised score also produced the fastest observed time of 10.546 seconds. The worst individual long-prompt error increased from 12.08% to 14.16%.

[Accuracy](accuracy.csv) is computed from distinct timed layouts. Each percentage error uses the measured median as denominator. The later-seed rows exclude layouts that also appeared among seeds 1–3. The models were developed while timings were available, so these checks are retrospective. [Pairwise rankings](ranking.csv) count ties in objective as unresolved. A small score difference can still be unreliable, especially for layouts with different generated text.

[Profiling](traces.csv) uses one annotated warmup on rank zero alongside five clean repeated measurements. GPU kernel durations may overlap. NCCL kernels include waiting. [Eight-GPU SFT](sft-checkpoints.csv) includes compiled work and memory. The gather and permutation columns estimate logical bytes crossing from the first host to the second from HLO groups, with two executions of the microbatch loop body. They are not hardware counters.

[Matched input-constraint diagnostics](pinned.csv) use the intermediate compiler build 13 with the partial-route option on the same saved strategy indices. The unconstrained runs used the original campaign build. Preserving contraction layouts reduced work from 14.20 to 7.20 TFLOP per GPU on seed 3 at 60 minutes and reduced step time from 2.927 to 1.950 seconds. Seed 3 at 15 minutes improved from 10.472 to 7.993 seconds. Training loss and gradient norms shifted slightly, and seed 1 at 10 minutes failed the compiled memory check. The IOPDDL control remained near 1.002 seconds. This is a separate execution experiment, excluded from the ten-seed figures.

# Mixed K/N projection pricing on the two-host V100 mesh

## What the trace showed

The previous worst error was a CP-SAT layout from seed 3 at 30 minutes. The original median was 7.485 seconds. Replaying the same serialized executable gave 7.494 seconds, with all eight ranks using the synchronized plugin. The HLO files had identical SHA-256 digests. The five clean replay samples in seconds were 7.529394, 7.494195, 7.512076, 7.480138 and 7.487056.

The annotated warmup took 7.528 seconds. Rank zero spent 6.199 seconds in NCCL kernels, including 3.081 seconds in identified cross-host all-gathers, 1.879 seconds in local all-gathers and 0.792 seconds in all-to-all. Other kernels summed to 1.249 seconds. The GPU intervals overlap by 0.057 seconds. NCCL time includes peer waits. Summed kernel durations cannot be used directly as corrections to a synchronized median.

In the down projection, the logical weight layout divided the 4,608 output channels into four local shards and the 36,864 contracting channels between hosts. The compiled step converted each local weight to BF16 and gathered a 1,152 × 36,864 matrix across each host pair. It ran the resulting matrix multiplication over the complete contracting dimension. The trace contained 92 such gathers across two microbatches, taking 1.289 seconds. There were also 46 cross-host gathers of 9,216 × 4,608 weights taking 0.657 seconds. A further 46 cross-host gathers of 4,096 × 4,608 weights took 0.306 seconds. The old shared-projection term required an unsplit output dimension. Its generic split-matrix term did not distinguish these activation layouts.

[Large cross-host gathers](gathers.csv) counts individual output tensors of at least 30 million bytes in the HLO for all 51 compiled layouts, including the 12 that exceeded the memory budget. A column beginning with h2 denotes a group of two GPUs across hosts. These are static occurrences, so loop bodies appear once. The HLO inventory is diagnostic and supplies no solver inputs.

## What changed

[Compiler build 16](https://github.com/ti2-group/jax-iopddl/commit/b52f00f) adds a cost to the existing edge between an activation and a BF16 projection. It considers an unbatched rank-three activation also used by a narrower projection. It checks the physical host axis on K, the local partition on N, and the proposed sharding of the producer. This covers expanding and contracting projections, including shared gate and up inputs. Several narrower consumers still generate one charge per projection. The original one-dimensional strategies remain available.

The charge uses the bytes in the gathered local output slice and the instruction execution count. The baseline rate is 0.16432 ns per gathered output byte from the earlier paired weight trace. Half the generic local split-matrix coefficient is subtracted because the input shard covers half the gathered bytes. The adjusted rate applies when the host axis partitions a non-contracting activation dimension. A replicated producer receives a discounted rate because propagation can retain K. A host split already aligned with K receives no extra charge. The exporter compensates for the global edge scale, keeping the incremental rate in physical units. Both new options default to zero.

## Saved-layout comparison

All variants used the same 39 timed assignments. The remaining 12 were excluded on compiled memory. The price profiles were selected with these observations available. They are retrospective checks on one machine configuration. Errors are absolute percentages relative to measured time.

| Profile | Edge scale | Generic split rate (ns/B) | Replicated fraction | Median | Mean | Maximum |
|---|---:|---:|---:|---:|---:|---:|
| Prior build 15 | 1.6 | 0.05 | Disabled | 9.01% | 13.37% | 37.04% |
| A | 1.6 | 0.05 | 0.50 | 8.34% | 10.68% | 29.32% |
| **B, selected** | **1.5** | **0.04** | **0.50** | **7.49%** | **9.70%** | **26.90%** |
| C | 1.6 | 0.04 | 0.75 | 7.32% | 9.97% | 28.47% |

[Per-layout results](frozen.csv) retain signed errors. B had the smallest mean and maximum. It improved 24 of 39 layouts and placed 22 within 10%. Seed 5 at 30 and 60 minutes improved from −36.33% and −36.75% to −5.23% and +1.85%. Seed 3 at 30 minutes improved from 4.712 to 5.552 seconds against 7.485 seconds, still 25.83% low. At 10 minutes the same seed has replicated inputs and the same logical down-projection weight split, yet the compiled step does not gather those full contracting slices. The estimate for that plan is 17.27% high. The remaining mismatch shows the limits of inferring the final propagation decision from a single graph edge. The largest remaining saved-layout error is +26.90% on seed 1 at 60 minutes.

## Reproduction

Use the [build 16 wheel hashes](../../calibration/volta/SHA256SUMS.mixed), [SFT profile](../../calibration/volta/sft-mixed-8.json) and `ALICE_PRICE_PROFILE=volta-mixed` for the CPU graph export, offline compilation and GPU replay. The existing [build 15 checks](../alice-revised) remain separate. The original four-GPU and eight-GPU inference profiles are unchanged. Only the eight-GPU SFT searches were repeated. The new pilot used separate search and replay directories. Each assignment was checked against its own graph and its exact integer objective. Only the graph normalization constant was subtracted in reporting.

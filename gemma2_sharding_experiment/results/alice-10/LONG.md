# Why some CP-SAT layouts run faster at 8,160 tokens

Two CP-SAT layouts took about 0.64 seconds less per request than the IOPDDL layout even though the scores slightly favored IOPDDL. **Prefill communication explains the advantage.** Decode was slower on the CP-SAT layouts.

| Frozen plan | Solver objective | Measured median | Repeat median | Traced prefill | Traced decode |
|---|---:|---:|---:|---:|---:|
| IOPDDL seed 2, 5 min | 11.785 | 11.460 | 11.480 | 9.434 | 2.324 |
| CP-SAT seed 1, 30 min | 11.790 | 10.815 | 10.800 | 8.315 | 2.568 |
| CP-SAT seed 2, 60 min | 11.790 | 10.828 | 10.803 | 8.325 | 2.611 |

All values are in seconds. Each median uses five synchronized requests, taking the slowest rank per request. A separate rank-zero GPU trace covers one warmup in the repeat run. The trace splits at the first decode loop kernel. These spans can include profiling overhead and do not sum to the clean median. Assignment bytes, executable hashes and token IDs matched between each original plan and its repeat. The two solvers produced different endings, with exactly 32 output tokens in every run.

## Why the objectives tie

Splitting the frozen graph at the decode loop and assigning edge costs to their source yields the following distribution. The prefill group also includes non-loop work.

| Layout | Prefill and other objective | Decode objective |
|---|---:|---:|
| IOPDDL | 9.3212 | 2.4642 |
| Both profiled CP-SAT plans | 9.5649 | 2.2253 |
| CP-SAT minus IOPDDL | +0.2437 | −0.2390 |

The model charges CP-SAT more for prefill and less for decode. The two deltas cancel to within 5 ms. The GPU measurements reverse both signs. The graph estimates sharding choices before final partitioning, kernel selection and scheduling. A near tie in that sum does not imply the same communication pattern in the executable.

## Where the time went

The IOPDDL executable has 92 INT8 and 92 BF16 all-gathers of shape 8,160 × 4,608 across the two hosts. The CP-SAT executables have zero cross-host gathers of those shapes. They perform 230 of each within the four-GPU host groups. This count covers these specific activation tensors. Both plans still use other cross-host collectives.

- Summed prefill all-gather kernel time fell from 2.276 seconds to about 0.69 seconds for the first CP-SAT example. Other collective work partly offset this gain.
- Time with NCCL kernels active and no other GPU kernels active on rank zero fell from 3.839 seconds to 2.569 and 2.591 seconds. GEMM-only time rose slightly, from 4.709 seconds to 4.785 and 4.775 seconds.
- Decode incurred an additional 0.24–0.29 seconds. In particular, the CP-SAT plans gather attention tensors on the full mesh during decode. The prefill savings were larger.

NCCL kernel durations include waiting. The comparison identifies where time was spent in these layouts and does not isolate a causal cost for each network operation. These diagnostics leave the solver objective and the timing plots unchanged.

[Profile measurements](long-profiles.csv) · [Compiled all-gather counts by layout](long-gathers.csv)

## Across ten seeds

On the 60-minute CP-SAT cutoff the median score was 11.805 s and the GPU median was 10.844 s. IOPDDL scored 11.785 s and took 11.460 s. The closest-scoring CP-SAT layouts avoid the 184 large cross-host gathers in the IOPDDL executable. The fastest measured checkpoint, CP-SAT seed 8 at 30 minutes, took 10.546 s. The detailed trace comparison above covers three representative layouts. The step always generates 32 tokens, but the continuations differ. Only two of 45 distinct long-prompt layouts matched all reference tokens.

See [the separate calibration study](../../calibration/volta/README.md) for retrospective scoring. The plotted objective and timings come from the original campaign.

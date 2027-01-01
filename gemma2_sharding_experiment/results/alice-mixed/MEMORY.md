# SFT memory failures and allocator retries

## Same comparison at 90% preallocation

Among eight-GPU CP-SAT checkpoints, 12 of 50 in the ten-seed campaign exceeded the 14 GiB compiled cap. One additional replay failed in NCCL and was recovered at 87%. Restricting that campaign to seeds 1–3 gives one compiled exclusion and one NCCL failure out of 15. In the revised pilot, six of 15 exceeded the compiled cap and four more failed in NCCL at 90%. The four recovered without changing the executable or the scheduler. No four-GPU or IOPDDL checkpoints failed in this pilot.

[Allocation records](memory.csv) show the reasons for the initial failures. The two rows with `used_for_final_checkpoint=False` are superseded provisional incumbents. They are excluded from the counts, timings and plots. The prior build 15 CP-SAT GPU campaign was stopped before it could provide a matched three-seed runtime comparison.

Three of the four NCCL failures recovered with 87% preallocation. This gives CUDA about 484 MiB more space outside the JAX pool on these devices. At 87% the JAX allocator reported a 14,728,298,496-byte limit. Seed 3 at 30 minutes needed 14,954,624,224 bytes including a 9.01 GiB temporary allocation. At 89% the limit was 15,068,037,120 bytes and the same executable completed. At 90% it had failed to allocate NCCL buffers. Lowering the fraction further would reduce the space available to JAX. The plots mark the adjusted replays with rings.

## Why the planner can miss a large allocation

The [solver conversion](https://github.com/ti2-group/jax-iopddl/blob/b52f00f/integrations/modern_jax/overlays/xla/xla/hlo/experimental/auto_sharding/auto_sharding_iopddl.cc#L109-L154) puts memory usage on tensor strategies over logical live intervals. Redistribution edges carry costs. After solving, XLA partitions the graph, fuses operations, schedules communication and assigns buffer offsets. The actual lifetimes of the resulting buffers are unavailable to that initial solver check. Exact crosscuts enforce the exported constraints but cannot account for storage missing from that graph.

For seed 1 at 15 minutes, the solver predicted 10.98 GiB, and the compiler required 30.79 GiB. XLA allocated 5.04 GiB for arguments, 25.60 GiB for temporaries and 0.16 GiB for outputs, rounded independently. The matching original ten-seed checkpoint compiled at 13.52 GiB. Strict recompiles using the original caches reproduced the recorded breakdowns.

The [scheduled HLO analysis](overlap.csv) follows each asynchronous gather start to its completion and checks XLA's allocation offsets for the wrapped operations. Across two BF16 shapes, 36,864 × 2,304 and 18,432 × 4,608, the original checkpoint used 45 synchronous gathers and one reused 162 MiB region. The revised checkpoint uses 92 direct gathers plus 70 asynchronous starts in the loop body. All 70 starts precede their corresponding completions, with disjoint output ranges totaling 11.07 GiB. That describes concurrent buffer reservations. Actual network transfers may serialize. Across all instances of these shapes the union of assigned ranges is 11.55 GiB.

The default GPU scheduler can move asynchronous starts earlier and completions later independently of the optional latency-hiding scheduler. The latter was off in the main pilot. On this 15-minute layout explicitly setting it to false left the footprint at 30.79 GiB. Enabling it with overlap limit one lowered the footprint to 14.44 GiB. Disabling asynchronous all-gathers alone brought it to 13.63 GiB. Disabling all asynchronous collectives gave 13.63 GiB as well. These are isolated compiler experiments.

## The two 60-minute exclusions

Seed 1 stayed at 26.34 GiB with synchronous gathers, from 30.06 GiB by default. Arguments account for 9.48 GiB and temporaries 16.69 GiB. In the scheduled loop body up to 15 expanded FP32 matrices of shape 18,432 × 4,608 have overlapping definition-to-last-use intervals. Each uses 324 MiB. The fused operations convert signed eight-bit weights and multiply by a broadcast scale. Some results feed an early concatenation and a much later matrix multiplication.

Seed 3 stayed at 14.24 GiB, 244 MiB above the cap. The FP32 conversion of a 128,000 × 4,608 vocabulary shard uses 2.20 GiB while 52 expanded 4,608 × 4,608 FP32 matrices of 81 MiB each are still live. Selectively recomputing those matrices closer to consumption is a candidate for investigation. Its memory and execution-time effects are untested.

[Buffer ranges](buffer-ranges.csv) list the ten largest groups by union of byte ranges for the default recompiles. Groups can reuse each other's memory at different times. Their sizes must not be added as independent peak components.

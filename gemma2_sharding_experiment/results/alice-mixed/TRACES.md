# What the fresh pilot still misses

The largest new residuals are layout dependent. All times below are in seconds. The synchronized medians use five clean samples per replay. The traces come from a separate annotated rank-zero warmup of each saved binary. The same two hosts, synchronized plugin, preallocation, graph and assignment were used in each diagnostic.

| Eight-GPU CP-SAT plan | Solver | GPU | Repeat | Gather model | Gather trace | All-to-all model | All-to-all trace |
|---|---:|---:|---:|---:|---:|---:|---:|
| SFT seed 2, 10 min | 3.329 | 4.472 | 4.473 | 1.316 | 1.625 | 0.513 | 1.395 |
| SFT seed 2, 30 min | 2.008 | 2.611 | 2.607 | 0.470 | 1.026 | 0.173 | 0.337 |
| SFT seed 3, 15 min | 2.044 | 2.997 | 2.990 | 0.538 | 1.384 | 0.166 | 0.271 |
| Medium seed 1, 5 min | 4.290 | 4.362 | 4.337 | 0.561 | 0.773 | 0.103 | 0.147 |
| Medium seed 2, 5 min | 4.303 | 5.204 | 5.182 | 0.518 | 1.287 | 0.064 | 0.214 |

## Method

For each collective family, the CPU exporter halved the corresponding startup and bandwidth coefficients. Each original strategy vector was checked against the new graph, including matching instruction and strategy tables, memory peak and legality. Twice the change in normalized objective estimates the portion sensitive to those prices. The remaining objective includes compute, fixed terms and propagation costs. It is not a pure compute measurement. Normalization is removed separately for each export.

[Graph sensitivities](sensitivity.csv) and [kernel durations](profiles.csv) are diagnostics. They never alter reported solver scores. A physical implementation can use different collectives than a logical redistribution. NCCL kernels include peer waiting, and summed intervals overlap by 0.068–0.415 seconds in these traces. Comparing model and trace by family locates discrepancies, but the differences are not independent additive corrections.

## Eight-GPU training

Seed 3 at 15 minutes underestimates step time by 31.8%. Its objective is just 36 ms above seed 2 at 30 minutes, while the measured step takes 386 ms longer. The seed 3 trace spends 358 ms more in all-gathers. Non-NCCL kernels take 0.872 and 0.890 seconds respectively. The model anticipates only a 68 ms difference in gather costs.

For seed 3 the compiled program performs 46 cross-host BF16 attention output weight gathers of shape 4,608 × 4,096. Those take 301 ms. A second group of 46 gathers including 2 × 36,864 × 128 activations takes 195 ms, and a third including 4,608 × 2,048 tensors takes 185 ms. The two seed 2 layouts each execute 44 query-weight gathers of shape 4,096 × 4,608, taking 299 and 284 ms. Applying the measured host-pair slope directly to the physical weight-gather shapes predicts 302 ms for seed 3 and 289 ms for seed 2. The single-transfer price is close once the actual operation and group are known.

The previous K-only propagation rule requires an unambiguous narrow sibling and a wider contracting than output dimension. A query projection shares its activation with several other projections and adapters. The output projection has the opposite aspect ratio. Neither is fully described by the K-only rule or the mixed K/N rule. Counting just these large weight operations also misses collective combinations and activation traffic.

For seed 2 at 10 minutes, 230 cross-host all-to-all calls on 2 × 64 × 2 × 18,432 BF16 tensors take 492 ms. The model assigns 273 ms to **all** host-axis all-to-all sensitivity on this plan. For the 30-minute plan it assigns 113 ms. The corresponding summed host-pair all-to-all kernel times are 839 and 144 ms. These measurements point to missing or differently lowered redistribution routes. Increasing the network coefficient globally would also increase the price of routes that already track the traced kernels closely.

## Medium inference

The two five-minute layouts have nearly identical objectives and both match the reference at all 32 positions. Their non-NCCL kernel totals differ by only 22 ms. The slower layout adds 513 ms in all-gathers and 300 ms in reductions and other NCCL kernels. The objective assigns it a slightly smaller gather cost. This is a separate inference discrepancy that the training-only profile leaves unchanged.

# Gemma 2 27B sharding on V100

The Alice pilot compares IOPDDL and the OR-Tools CP-SAT solver bundled with XLA. Each mesh and workload uses the same fixed INT8 Gemma 2 27B checkpoint and one calibrated cost model per solver pair.

| Mesh | Placement | Inference prompt lengths | SFT |
|---|---|---|---|
| 1 × 4 | Four V100-SXM2-16GB GPUs on one host | 512 and 2,048 tokens | Yes |
| 2 × 4 | Four V100-SXM2-16GB GPUs on each of two hosts | 512, 2,048 and 8,160 tokens | Yes |

Inference runs the original dot-based prefill and decode. The prompt fixtures are pretokenized reading-comprehension prompts based on *Alice's Adventures in Wonderland*. Greedy generation always produces exactly 32 output tokens. The [A6000 reference completions](a6000-completions.json) record the exact token IDs and prompt hashes. Run `python3.12 gemma2_sharding_experiment/verify_alice.py` to check the fixtures. When reporting GPU outputs, compare them against the matching reference and retain any mismatches in the data.

SFT uses one BF16, rank-16 LoRA AdamW update. Each step uses two microbatches of two 128-token sequences. Check finite loss and gradient norm, one optimizer update, and changes to all 322 adapter B matrices.

## Environment and inputs

Use Linux x86-64, Python 3.12 and the five wheels from the Alice rc12 bundle built from the [Volta pricing and reporting branch](https://github.com/ti2-group/jax-iopddl/tree/codex/volta-pricing-reporting). The wheel directory must include its `SHA256SUMS`. The installer retains the runtime dependencies from `uv.lock` and uses the verified wheel bundle for JAX, jaxlib, jax-iopddl and both CUDA components. The same environment runs CPU planning, offline compilation and GPU replay.

```bash
bash gemma2_sharding_experiment/setup-alice.sh /shared/alice-wheels /shared/alice-venv
```

The [four frozen calibration files](alice-prices) include the saved CUDA target, mesh shape, device IDs and pricing data. The SFT and inference tables are specific to their respective workloads. The 1 × 4 price model treats the four V100s as a local group. The 2 × 4 model distinguishes collectives within a host, paired cross-host collectives, and collectives spanning all eight GPUs.

Use a frozen checkpoint with `config.json` and the safetensors weights and index. No weights are distributed here. To reproduce the compatible checkpoint, accept the [Gemma terms](https://huggingface.co/google/gemma-2-27b), authenticate with your account, and run the checkpoint preparation script. Allow about 110 GB of downloads and 40 GB of working space plus the runtime and caches.

```bash
uvx --from huggingface-hub hf auth login
export MODEL=/shared/gemma-2-27b-bnb-int8
uv run --script gemma2_sharding_experiment/prepare_gemma.py "$MODEL"
python3.12 gemma2_sharding_experiment/prepare_gemma.py --check "$MODEL"
```

## Plan and replay

Start with seeds 1–3, exact crosscuts and the same 14 GiB solver and compiled-memory caps on both meshes. IOPDDL uses eight forks and a 300-second limit. CP-SAT uses eight workers, with checkpoints at 300, 600, 900, 1,800 and 3,600 seconds from the native search clock. The final cutoff is the CP-SAT search limit. Replays use the lowest validated feasible objective published by each cutoff. Keep missing checkpoints and failed builds in the trial table.

Run the CPU submission from the repository root. It requests exclusive `b_standard` nodes with 48 CPUs and all memory (`--mem=0`). Use the same allocation flags for offline compilation.

```bash
/shared/alice-venv/bin/python gemma2_sharding_experiment/schedule.py submit \
  --run /shared/alice-pilot --checkpoint "$MODEL"
```

Use a new run directory for changed workload selections or model inputs. `--mesh`, `--workload` and `--solver` can select subsets. The CPU exporter saves the priced graph and native request through `Optimizer.export`. `ShardingProblem.solve` retains each validated incumbent with its publication timestamp, raw objective, memory bound and assignment. Match each replay to the frozen graph, plan and model digests.

For the distributed replay, launch four ranks per host with one visible GPU per rank. Use host-major device IDs 0–3 and, on the second host, 4–7. Bind the GPUs and CPU cores consistently within each allocation. The tested transport is the synchronized Cornelis PSM2 NCCL plugin. Pin a single plugin build for every rank and verify the checksum and NCCL transport logs. Use the site-specific Omni-Path interface, one HFI transport, and host staging with GPUDirect disabled. Keep the existing XLA scheduler and 90% BFC preallocation.

Compile on the exclusive CPU nodes with the saved Volta target and a complete XLA autotuning cache from the same GPU stack. If the cache lacks configurations for a new plan, collect the required tuning on the target GPUs and repeat the strict CPU build. Verify the executable digest, assignment and model hashes, and compiled memory before GPU replay. Load the serialized executable for GPU timing. Identical strategy vectors on the same workload, mesh and model may share their compiled executable and timing record. Retain the timing association for every checkpoint.

Inference uses three warmups and five measured requests. SFT uses two warmups and five measured steps from the same initial state. Put input placement and result verification outside the timer. Take the slowest rank in each sample and the median of those five samples. The standalone `measure.py` is the earlier single-process live compilation driver. Its optional single-A6000 reference mode is separate from the V100 pilot.

## Objectives, measured times and swarm plots

The solver's raw integer objective is preserved in each assignment. XLA adds a graph-wide normalization constant when it moves negative edge costs into nonnegative tables. The value is independent of the chosen layout. CSVs and plots subtract it once for readability. In the Alice CSV, `objective_ns` means `raw_objective_ns - normalization_ns`. This is a solver score expressed in nanoseconds. `measured_ns` records the median measured GPU time. The figures use these two columns directly.

The plot input has columns `mesh,workload,solver,seed,checkpoint,objective_ns,measured_ns,status`. Use `4` or `8` for mesh, `iopddl` or `cp_sat` for solver and seconds for the checkpoint. Supply `ok` for a completed replay and leave its measured time blank on missing or failed replays. An available objective can still appear in the objective figure when the replay is absent. A returned solver vector is archived separately from the fixed checkpoints.

```bash
uv run --locked --extra plots python gemma2_sharding_experiment/plot_alice.py \
  /shared/alice-pilot/results.csv --out-dir /shared/alice-pilot/plots
```

Use `analyze.py --pilot RUN --output results.csv` to collect the same columns from the standalone launcher trial directories. The plot command creates objective and runtime swarms in PNG and PDF, with one marker per seed and budget. Axes are shared across meshes within each workload for a meaningful comparison.

The earlier [paper trials](results/gemma.csv) and [extended two-device SFT searches](results/gemma-sft2-extended.csv) remain available. They used different fixtures and topologies. Their reproduction instructions are available at [the archived revision](https://github.com/ti2-group/iopddl_experiments/tree/ba0dff42b313322cbeeaee30edbf6198d3faf568/gemma2_sharding_experiment).

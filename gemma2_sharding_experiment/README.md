# Gemma 2 27B sharding on V100

The Alice benchmark compares IOPDDL and the OR-Tools CP-SAT solver bundled with XLA. Each mesh and workload uses the same fixed INT8 Gemma 2 27B checkpoint and one calibrated cost model per solver pair.

| Mesh | Placement | Inference prompt lengths | SFT |
|---|---|---|---|
| 1 × 4 | Four V100-SXM2-16GB GPUs on one host | 512 and 2,048 tokens | Yes |
| 2 × 4 | Four V100-SXM2-16GB GPUs on each of two hosts | 512, 2,048 and 8,160 tokens | Yes |

Inference runs the original dot-based prefill and decode. The prompt fixtures are pretokenized reading-comprehension prompts based on *Alice's Adventures in Wonderland*. Greedy generation always produces exactly 32 output tokens. The [A6000 reference completions](a6000-completions.json) record the exact token IDs and prompt hashes. Run `python3.12 gemma2_sharding_experiment/verify_alice.py` to check the fixtures. When reporting GPU outputs, compare them against the matching reference and retain any mismatches in the data.

SFT uses one BF16, rank-16 LoRA AdamW update. Each step uses two microbatches of two 128-token sequences. Check finite loss and gradient norm, one optimizer update, and changes to all 322 adapter B matrices.

## Ten-seed results

[Ten-seed timings, solver scores, paired plots and output stability](results/alice-10/README.md) include all seven workload and GPU combinations. Each row in [the checkpoint table](results/alice-10/alice.csv) references its physical replay through `replay_id`. Repeated layouts share the same five timing samples. A layout above the compiled memory limit retains its objective and has no GPU time.

The [three-seed pilot](results/alice/README.md) is archived separately. The [long-prompt comparison](results/alice-10/LONG.md) explains why similar scores produced different GPU times. The [candidate cost calibration](calibration/volta/README.md) is a retrospective check on frozen layouts. It does not replace the original solver scores in the figures.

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

Use seeds 1–10, exact crosscuts and the same 14 GiB solver and compiled-memory caps on both meshes. IOPDDL uses eight forks and a 300-second limit. CP-SAT uses eight workers, with checkpoints at 300, 600, 900, 1,800 and 3,600 seconds from the native search clock. The final cutoff is the CP-SAT search limit. Replays use the lowest validated feasible objective published by each cutoff. Keep missing checkpoints and failed builds in the trial table.

Run the CPU submission from the repository root. It requests exclusive `b_standard` nodes with 48 CPUs and all memory (`--mem=0`). Use the same allocation flags for offline compilation.

```bash
/shared/alice-venv/bin/python gemma2_sharding_experiment/schedule.py submit \
  --run /shared/alice-ten --checkpoint "$MODEL"
```

Use a new run directory for changed workload selections or model inputs. `--mesh`, `--workload` and `--solver` can select subsets. The CPU exporter saves the priced graph and native request through `Optimizer.export`. `ShardingProblem.solve` retains each validated incumbent with its publication timestamp, raw objective, memory bound and assignment. Match each replay to the frozen graph, plan and model digests.

### Compile and replay a saved checkpoint

[replay_alice.py](replay_alice.py) uses the frozen exports and assignments from the CPU submission. A measurement loads a serialized executable and checks the graph, model, assignment, wheel bundle, prompt, executable and autotuning cache digests. The compile and replay both use the default scheduler. Make one call per workload, mesh, solver, seed and checkpoint. The following example replays a 15-minute CP-SAT checkpoint on eight GPUs.

```bash
export ALICE_ENV=/shared/alice-venv
export ALICE_REPO=/shared/iopddl_experiments
driver="$ALICE_REPO/gemma2_sharding_experiment/replay_alice.py"
rank_wrapper="$ALICE_REPO/gemma2_sharding_experiment/bind-alice-rank.sh"
trial=(--run /shared/alice-ten --checkpoint "$MODEL" --mesh 8 \
  --workload inference-medium --solver cp_sat --seed 1 --cutoff 900)
compile_flags=(--cache /shared/volta-autotune/synchronized-v100.textproto)

sbatch --partition=b_standard --exclusive --nodes=1 --ntasks=1 --cpus-per-task=48 \
  --mem=0 --time=01:30:00 \
  --wrap="$(printf '%q ' "$ALICE_ENV/bin/python" "$driver" compile "${trial[@]}" "${compile_flags[@]}")"
```

The cache files contain XLA V100 tuning results from the same GPU stack. Add `--cache` for each compatible file in increasing order of precedence. The compiler requires full cache coverage. A compile failure with status `cache_miss` means the input cache was absent or the compiler needed a configuration it did not cover. Run the separate `tune` step below on the V100 allocation and repeat the same CPU build. The CPU compiler will automatically include the saved plan's rank-zero tuning record. Compiled peaks over the 14 GiB cap are recorded as memory failures.

Request four local V100s per host. Use one host for mesh 4 or two hosts for mesh 8. Inside the allocation, set the synchronized Cornelis PSM2 plugin path and its checked SHA-256, the NCCL socket interface on that site, and a free coordination endpoint on the first allocated host. The wrapper validates the pinned plugin and sets four ranks per host with one visible GPU each. The executable loader verifies host-major global IDs, GPU type and 90% BFC preallocation.

```bash
export ALICE_PSM2_PLUGIN=/shared/cornelis/synchronized/libnccl-net.so
export ALICE_PSM2_SHA256='<verified-plugin-sha256>'
export ALICE_SOCKET_IFNAME='=<site-fabric-interface>'
export ALICE_COORDINATOR_ADDRESS='<first-allocated-host>:<unused-port>'
step=(--exact --nodes=2 --ntasks=8 --ntasks-per-node=4 --cpus-per-task=2 \
  --gres=gpu:v100:4 --distribution=block:block --cpu-bind=threads --gpu-bind=none \
  --mpi=none --kill-on-bad-exit=1 --output=alice-%J-rank-%t.log)

# Run only for missing cache entries. If no compatible base cache is available,
# omit compile_flags here and on the next CPU compile.
srun "${step[@]}" "$rank_wrapper" "$ALICE_ENV/bin/python" "$driver" tune "${trial[@]}" "${compile_flags[@]}"

# After the strict CPU compile succeeds, time the saved executable.
srun "${step[@]}" "$rank_wrapper" "$ALICE_ENV/bin/python" "$driver" measure "${trial[@]}"
```

For four GPUs, use `--mesh 4`, `--nodes=1` and `--ntasks=4`. Verify that the rank logs report `Using network psm2-nccl` and that the two-host run uses `NET/psm2-nccl` across hosts. The wrapper uses the site's interface and host staging with GPUDirect disabled. Keep a single plugin build and the same two CPU threads per rank across the campaign. The timing code can place separate NCCL progress threads on those two CPUs when multiple communicators start.

Inference uses three warmups and five measured requests. SFT uses two warmups and five measured steps from the same initial state. Input placement and verification are outside the timer. The collector uses the median of the five slowest-rank samples. It preserves every checkpoint's association with the exact measured assignment and the measured token references.

```bash
"$ALICE_ENV/bin/python" "$driver" collect --run /shared/alice-ten --output /shared/alice-ten/results.csv
```

The standalone `measure.py` is the earlier single-process live compilation driver. Its optional single-A6000 reference mode is separate from the V100 pilot.

## Objectives, measured times and swarm plots

The solver's raw integer objective is preserved in each assignment. XLA adds a graph-wide normalization constant when it moves negative edge costs into nonnegative tables. The value is independent of the chosen layout. CSVs and plots subtract it once for readability. In the Alice CSV, `objective_ns` means `raw_objective_ns - normalization_ns`. This is a solver score expressed in nanoseconds. `measured_ns` records the median measured GPU time. The figures use these two columns directly.

The plot input has columns `mesh,workload,solver,seed,checkpoint,objective_ns,measured_ns,status`. Use `4` or `8` for mesh, `iopddl` or `cp_sat` for solver and seconds for the checkpoint. Supply `ok` for a completed replay and leave its measured time blank on missing or failed replays. An available objective can still appear in the objective figure when the replay is absent. A returned solver vector is archived separately from the fixed checkpoints.

```bash
uv run --locked --extra plots python gemma2_sharding_experiment/plot_alice.py \
  /shared/alice-ten/results.csv --out-dir /shared/alice-ten/plots
```

The distributed replay collector produces those columns directly. Use `analyze.py --pilot RUN --output results.csv` for the older single-process timing records. The plot command writes a single figure as `alice-swarm.png` and `alice-swarm.pdf`. Each panel has 12 ticks. Every solver and budget has two adjacent ticks with the objective on the left and measured GPU time on the right. Seed order stays fixed across each pair. Open the self-contained `alice-swarm.html` in a browser to highlight both points and read their exact values together. Both metrics and both meshes use the same vertical scale within a workload. The input may also contain a subset of seeds, including the original three-seed pilot.

The earlier [paper trials](results/gemma.csv) and [extended two-device SFT searches](results/gemma-sft2-extended.csv) remain available. They used different fixtures and topologies. Their reproduction instructions are available at [the archived revision](https://github.com/ti2-group/iopddl_experiments/tree/ba0dff42b313322cbeeaee30edbf6198d3faf568/gemma2_sharding_experiment).

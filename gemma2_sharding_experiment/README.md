# Gemma 2 27B sharding experiment

Compare the default node-penalty IOPDDL solver with XLA's native CP-SAT on one frozen INT8 Gemma 2 27B LoRA SFT update. The checkpoint uses the Gemma 2 27B architecture and bitsandbytes row-wise INT8 storage. The step uses BF16 computation, rank-16 adapters, two microbatches of two 128-token sequences, and AdamW.

| Mesh | Placement | Solver cap per GPU | Replay cap per GPU |
|---|---|---:|---:|
| 2 | Two RTX A6000s, rubrecht | 43 GiB | 51,527,024,640 bytes |
| 1 × 4 | Four V100-SXM2-16GB GPUs, Ara node292 | 14 GiB | 14 GiB |
| 2 × 4 | Eight V100-SXM2-16GB GPUs, Ara node290 | 14 GiB | 14 GiB |

Each mesh has untied and exact-crosscut arms, with seeds 1–10 for each solver. IOPDDL uses eight forks and a 300-second limit. CP-SAT uses eight workers and a single 3,600-second search per seed. Its 300-, 1,800-, and 3,600-second checkpoints use the earliest publication of the lowest exact feasible graph objective by that cutoff. The distinct solver return is recorded and replayed separately. Exact crosscuts are regenerated from each wheel export and its corresponding HLO.

## Set up the environment

Use Linux x86_64, CPython 3.12, and a CUDA 12
[jax-iopddl release bundle](https://github.com/ti2-group/jax-iopddl/releases)
with the staged sharding API. The bundle supplies `jax-iopddl` and the four
matching patched JAX wheels. The CP-SAT runner ships inside `jaxlib`.

From the repository root, sync the locked `gemma2` runtime group. Extract the
release bundle and verify its `SHA256SUMS` before installing its five wheels
into the same environment.

```bash
module load intel/python/2025.0.0 nvidia/cuda/12.4.0
UV_PROJECT_ENVIRONMENT=/path/to/venv uv sync --locked --only-group gemma2 --python 3.12
uv pip install --python /path/to/venv/bin/python --no-deps --reinstall /path/to/cuda12-bundle/*.whl
```

The Python driver uses `Optimizer.export` to capture the priced graph and the
solver input, `ShardingProblem.solve` for the CPU search, and
`Optimizer.replay` for each verified GPU assignment. CP-SAT's search clock
starts just before the native SAT interface, after construction of the
XLA model.

The model input is a local checkpoint with `config.json` and the safetensors
weights and index. Use the same frozen checkpoint on both machines. The
`cost-model-*.json` files bundle the original price tables with the saved XLA
CUDA target, allocator limit, mesh, axis names, and device order. The target
fields and price tables are JSON objects and arrays. Their prices are specific
to the three listed placements.

## Schedule the solves and GPU measurements

On the submission host, load the site modules before submitting if the
environment needs them. Use paths that the workers can read.

```bash
cd gemma2_sharding_experiment
/path/to/venv/bin/python schedule.py submit \
  --run /shared/gemma-run --checkpoint /shared/gemma-2-27b-bnb-int8 \
  --gpu-4-node node292 --gpu-8-node node290
```

Slurm places exports and all 120 solves on available nodes in `b_standard`
with 112 GiB per task by default. Override these with `--cpu-partition`
and `--cpu-memory` (for example, `--cpu-memory 120G`). Add `--account`
to override your default Slurm account. The four-
and eight-GPU replays run in separate exclusive allocations on the specified
GPU nodes after the solves.
The scheduler saves job IDs and logs in `gemma-run/slurm/`. The batch file
only launches the selected task. The Python driver applies the recorded
CUDA compiler flags, V100 NCCL settings, and replay allocator settings
before initializing JAX. CPU solves set CPU threading and have no CUDA
runtime setup.

## Replay two GPUs on a separate host

Once the CPU solves finish, run the following from the two-GPU host. The
SSH alias in `--from-run` identifies the machine where the solves wrote their
results.

```bash
/path/to/venv/bin/python measure.py --mesh 2 \
  --from-run ara:/shared/gemma-run --run /local/gemma-run \
  --checkpoint /local/gemma-2-27b-bnb-int8
```

`--from-run` uses rsync to copy the saved assignments, solve summaries,
and batch and checkpoint-verification files for this mesh. The native
request, solver graph, and incumbent journals stay in the shared run.
The local driver checks the GPUs before timing and replays cases sequentially.
Add `--arm untied --solver iopddl --seed 1` for one case. Omit
`--from-run` to reuse a local copy or replay a shared path directly.

Replay compares the new compiler export with the saved solver graph, verifies the objective, hard pairs and live-node cap, then times two warmups and five synchronized steps from identical state. A compiled guard or allocator failure permits one latency-hiding retry. The selection rule uses solver objective and the memory guard. Every successful replay checks loss, gradient norm and all 322 adapter B matrices.

## CSV

Run the analyzer on the shared run or on a copy with the local measurements.
To add the two-GPU measurements to the shared run, copy back just the replay
outputs from the local host:

```bash
rsync -a --prune-empty-dirs --include='*/' --include='replay.json' \
  --include='replay-*/***' --exclude='*' \
  /local/gemma-run/2/ ara:/shared/gemma-run/2/
```

The analyzer emits explicit rows for pending trials, missing plans, memory failures, and completed replays.

```bash
python analyze.py /path/to/run --output /path/to/results.csv
```

The output includes seeds, mesh, solver and arm, checkpoint and return rows, publication and solve clocks, exact objective, live bytes, compiled bytes, GPU median, all warmup and timing samples, loss, gradient norm, and links to the raw artifacts. Times for the optimization and GPU measurement are independent.

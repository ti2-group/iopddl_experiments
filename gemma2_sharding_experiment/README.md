# Gemma 2 27B sharding experiment

Compare the default node-penalty IOPDDL solver with XLA's native request CP-SAT path on one frozen INT8 Gemma 2 27B LoRA SFT update. The checkpoint uses the Gemma 2 27B architecture and bitsandbytes row-wise INT8 storage. The step uses BF16 computation, rank-16 adapters, two microbatches of two 128-token sequences, and AdamW.

| Mesh | Placement | Solver cap per GPU | Replay cap per GPU |
|---|---|---:|---:|
| 2 | Two RTX A6000s, rubrecht | 43 GiB | 51,527,024,640 bytes |
| 1 × 4 | Four V100-SXM2-16GB GPUs, Ara node292 | 14 GiB | 14 GiB |
| 2 × 4 | Eight V100-SXM2-16GB GPUs, Ara node290 | 14 GiB | 14 GiB |

Each mesh has untied and exact-crosscut arms, with seeds 1–10 for each solver. IOPDDL uses eight forks and a 300-second limit. CP-SAT uses eight workers and a single 3,600-second search per seed. Its 300-, 1,800-, and 3,600-second checkpoints use the earliest publication of the lowest exact feasible graph objective by that cutoff. The distinct solver return is recorded and replayed separately. Exact crosscuts are regenerated from each wheel export and its corresponding HLO.

## Set up the environment

Use Python 3.12 and the five matching CUDA 12 wheels from the
[jax-iopddl release](https://github.com/ti2-group/jax-iopddl/releases/tag/v0.1.0-rc.6).
The native request runner ships inside the matching `jaxlib` wheel.

From the repository root, create the locked runtime environment. Extract the
CUDA 12 bundle and verify its `SHA256SUMS` before installing the five wheels.

```bash
module load intel/python/2025.0.0 nvidia/cuda/12.4.0
UV_PROJECT_ENVIRONMENT=/path/to/venv uv sync --locked --only-group gemma2 --python 3.12
uv pip install --python /path/to/venv/bin/python --no-deps --reinstall /path/to/cuda12-bundle/*.whl
```

The Python driver uses `Optimizer.export` to capture the priced graph and the
native request, `ShardingProblem.solve` for the CPU search, and
`Optimizer.replay` for each verified GPU assignment. CP-SAT's search clock
starts just before the native SAT interface, after construction of the
request's MIP.

The model input is a local checkpoint with `config.json` and the safetensors
weights and index. Use the same frozen checkpoint on both machines. The
`cost-model-*.json` files bundle the original price tables with the saved XLA
CUDA target, allocator limit, mesh, axis names, and device order. Their prices
are specific to the three listed placements.

## Ara CPU optimization and GPU replay

```bash
cp config.example.sh config.sh
# Set the absolute paths for this installation in config.sh.
bash schedule.sh config.sh /path/to/new-run
```

The first job exports all three meshes offline on the selected Ara CPU node. The solver array runs the full 120-trial matrix on that same configurable node, using up to two trials at a time by default. The script queues separate exclusive node292 and node290 replay arrays with dependencies on the CPU stage. The printed job IDs and Slurm logs are saved under `new-run/slurm/`.

For Rubrecht, copy the completed results tree or its `2/` subtree to local storage and use a local config with the identical wheel bundle and checkpoint paths. Run a single verification or replay the complete two-GPU matrix. The script checks for existing GPU work and runs replays sequentially.

```bash
bash verify_rubrecht.sh rubrecht-config.sh /path/to/local-run untied iopddl 1
bash verify_rubrecht.sh rubrecht-config.sh /path/to/local-run
```

Replay compares the new compiler export with the saved solver graph, verifies the objective, hard pairs and live-node cap, then times two warmups and five synchronized steps from identical state. A compiled guard or allocator failure permits one latency-hiding retry. The selection rule uses solver objective and the memory guard. Every successful replay checks loss, gradient norm and all 322 adapter B matrices.

## CSV

Run the analyzer on Ara or on a merged copy of the results tree that also contains the rubrecht measurements. It emits explicit rows for pending trials, missing plans, memory failures, and completed replays.

```bash
python analyze.py /path/to/run --output /path/to/results.csv
```

The output includes seeds, mesh, solver and arm, checkpoint and return rows, publication and solve clocks, exact objective, live bytes, compiled bytes, GPU median, all warmup and timing samples, loss, gradient norm, and links to the raw artifacts. Times for the optimization and GPU measurement are independent.

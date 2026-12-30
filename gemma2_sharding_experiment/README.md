# Gemma 2 27B sharding experiment

Compare the default node-penalty IOPDDL solver with XLA's native CP-SAT
on frozen INT8 Gemma 2 27B. Both workloads use the same local bitsandbytes
checkpoint and the saved calibration for each mesh.

| Mesh | Placement | SFT | Inference prompt lengths | Solver cap per GPU | Replay cap per GPU |
|---|---|---|---|---:|---:|
| 1 | One RTX A6000 | — | 512 and 8,160, baseline | — | 51,527,024,640 bytes |
| 2 | Two RTX A6000s | Yes | 512 and 8,160 | 43 GiB | 51,527,024,640 bytes |
| 1 × 4 | Four V100-SXM2-16GB GPUs, node292 | Yes | 512 | 14 GiB | 14 GiB |
| 2 × 4 | Eight V100-SXM2-16GB GPUs, node290 | Yes | 512 and 8,160 | 14 GiB | 14 GiB |

SFT is one BF16, rank-16 LoRA AdamW update using two microbatches of two
128-token sequences. Inference times one dense prefill followed by greedy
generation of 32 tokens from a KV cache. The long prompt extends the archived
512-token prompt by repeating its 511 non-BOS tokens.

Each optimized case has untied and exact-crosscut arms and ten seeds per
solver. IOPDDL uses eight forks and a 300-second limit throughout. CP-SAT
uses eight workers and one search per seed, with the following checkpoints:

| Workload and mesh | CP-SAT checkpoints (seconds) |
|---|---|
| Inference, 2 or 4 GPUs | 300 |
| Inference, 8 GPUs, both prompt lengths | 60, 120, 300, 900, 1,800 |
| SFT, 2 GPUs | 300, 900, 1,800, 3,600 |
| SFT, 4 or 8 GPUs | 300, 1,800, 3,600 |

The final cutoff is the search budget. Each cutoff retains the earliest
publication of the lowest exact feasible graph objective. CP-SAT's solver
return is saved and replayed separately. Exact crosscuts are regenerated
from each wheel export and its corresponding HLO.

## Prepare the checkpoint

Accept the [Gemma terms on Hugging Face](https://huggingface.co/google/gemma-2-27b) and authenticate with your own account. Recorded results require no model access. For fresh replay, run the following from the repository root on Linux with a CUDA GPU. Choose an empty output directory outside the repository. Allow about 110 GB of downloads and 40 GB of working space plus the Python environment and caches.

~~~bash
uvx --from huggingface-hub hf auth login
export MODEL="$HOME/gemma-2-27b-bnb-int8"
uv run --script gemma2_sharding_experiment/prepare_gemma.py "$MODEL"
~~~

[prepare_gemma.py](prepare_gemma.py) downloads [revision 938270f](https://huggingface.co/google/gemma-2-27b/tree/938270f5272feb02779b55c2bb2fffdd0f53ff0c) one FP32 shard at a time. It uses bitsandbytes 0.50.2 Int8Params for projection matrices and BF16 for embeddings and normalization weights. It retains the 24-shard layout and per-row scales used by the JAX loader. No weights are distributed. Rerun the same command after an interruption.

The script verifies the configuration and all shards against [`checkpoint.sha256`](checkpoint.sha256). It checks the index after sorting JSON keys because the original exporter used unordered sets. The manifest retains the original byte digest for archival comparisons. For an existing checkpoint, run [`python3.12 gemma2_sharding_experiment/prepare_gemma.py --check "$MODEL"`](prepare_gemma.py). Report any mismatch separately before comparing timings.

The [recorded trials](results/gemma.csv) combine measurements from two RTX A6000s on a separate server (`a6000-server` in `replay_host`) and four V100s on the GPU cluster. The eight-GPU rows contain search results only. [collect_gemma.py](collect_gemma.py) combines analyzer exports and checks matching assignments. The [additional two-device SFT searches](results/gemma-sft2-extended.csv) have no matching measurements.

## Set up the environment

Use Linux x86_64 and CPython 3.12. The locked `gemma2` dependency group
pins the five CUDA 12 wheels from
[jax-iopddl v0.1.0-rc.11](https://github.com/ti2-group/jax-iopddl/releases/tag/v0.1.0-rc.11)
and the runtime dependencies. The CP-SAT runner ships inside `jaxlib`.

From the repository root, sync a fresh benchmark environment. uv verifies the
release wheel hashes during installation. The measurements already archived
here used rc8. Keep existing campaign directories separate from rc11 reruns.

```bash
module load intel/python/2025.0.0 nvidia/cuda/12.4.0
UV_PROJECT_ENVIRONMENT=/path/to/venv uv sync --locked --only-group gemma2 --python 3.12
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
environment needs them. Use paths that the workers can read. Replace
the example node names and partition names with those used by your cluster.

```bash
cd gemma2_sharding_experiment
/path/to/venv/bin/python schedule.py submit \
  --run /shared/gemma-run --checkpoint /shared/gemma-2-27b-bnb-int8 \
  --gpu-4-node node292 --gpu-8-node node290
```

Slurm places exports and all **320 solves** on available nodes in
`b_standard` with 112 GiB per CPU task by default. Override these with
`--cpu-partition` and `--cpu-memory` (for example, `--cpu-memory 120G`).
Add `--account` to override your default Slurm account.

The full submission uses **99 Slurm tasks**. The three export tasks prepare one
mesh each. The 60 one-hour CP-SAT trials each get their own task in
mesh-specific arrays. Ten extended-solve tasks pack four 30-minute
eight-GPU inference CP-SAT trials per task. Sixteen short-solve tasks group
the five-minute trials for each exported graph. Each trial starts a fresh
process. The four- and eight-GPU replay arrays group up to 20 cases per task
in exclusive allocations on the selected GPU nodes. Each waits for the
short-solves array and any longer solve arrays for its mesh.

If SFT is already complete, use a fresh run directory and select the two
inference workloads. To replay only the four-GPU inference cases on the cluster,
also select mesh 4:

```bash
/path/to/venv/bin/python schedule.py submit \
  --run /shared/gemma-inference-run --checkpoint /shared/gemma-2-27b-bnb-int8 \
  --workload inference-short --workload inference-long \
  --replay-mesh 4 --gpu-4-node node292
```

This exports and solves all five inference mesh/prompt combinations
(200 trials) and replays the 40 short-prompt cases on four GPUs. It uses
25 Slurm tasks: three exports, ten short-solve tasks, ten extended-solve
tasks, and two replay tasks. The four-GPU replays wait for successful
exports and the short-solve array.

To collect the new checkpoints after an earlier run, use separate fresh
run directories and limit the submission to the affected meshes and CP-SAT:

```bash
/path/to/venv/bin/python schedule.py submit \
  --run /shared/gemma-inference-8gpu-extended --checkpoint /shared/gemma-2-27b-bnb-int8 \
  --workload inference-short --workload inference-long --mesh 8 --solver cp_sat \
  --replay-mesh 8 --gpu-8-node node290

/path/to/venv/bin/python schedule.py submit \
  --run /shared/gemma-sft-2gpu-extended --checkpoint /shared/gemma-2-27b-bnb-int8 \
  --workload sft --mesh 2 --solver cp_sat
```

The eight-GPU command queues 40 solves and their replays on the cluster. The
two-GPU command queues 20 solves. Replay those on the two-GPU server
with `--workload sft --solver cp_sat`. A GPU node argument is required for
each selected replay mesh with cases on the cluster. Omitting the selectors runs
the full matrix.

Existing jobs also count toward the site's 100-task limit. If an array
would exceed the limit, submission pauses at that array. Repeat the same
command with the same selections when slots free up to continue from the
saved job IDs. Use a fresh run directory and checkout for the new
checkpoint schedule so submitted jobs retain their original task mapping.

The scheduler saves job IDs and logs in `gemma-run/slurm/`. The batch file
only launches the selected task. The Python driver applies the recorded
CUDA compiler flags, V100 NCCL settings, and replay allocator settings
before initializing JAX. CPU solves set CPU threading and have no CUDA
runtime setup.

## Replay two GPUs on a separate host

Once the CPU solves finish, run the following from the two-GPU host. Replace
`cluster-login` in the commands below with the SSH alias of a host that can
access the shared run directory.

```bash
/path/to/venv/bin/python measure.py --mesh 2 \
  --from-run cluster-login:/shared/gemma-run --run /local/gemma-run \
  --checkpoint /local/gemma-2-27b-bnb-int8
```

`--from-run` uses rsync to copy the saved assignments, solve summaries,
and batch and checkpoint-verification files for this mesh. The native
request, solver graph, and incumbent journals stay in the shared run.
The local driver checks the GPUs before timing and replays cases sequentially.
Add `--workload sft`, `--workload inference-short`, or
`--workload inference-long` to select one workload. Add
`--arm untied --solver iopddl --seed 1` as well for one case. Omit
`--from-run` to reuse a local copy or replay a shared path directly.

## One-GPU inference baseline

On the same server, use one RTX A6000 and the same checkpoint to measure both prompts:

```bash
CUDA_VISIBLE_DEVICES=0 /path/to/venv/bin/python measure.py --mesh 1 \
  --run /local/gemma-run --checkpoint /local/gemma-2-27b-bnb-int8
```

This compiles and measures both workloads on one device without a solve.
It writes to `1/inference-short/baseline/` and
`1/inference-long/baseline/`. Add `--workload inference-short` or
`--workload inference-long` to run a single prompt.

Replay verifies the regenerated graph and saved assignment, including hard
pairs and live-node memory. If the compiled plan exceeds the memory cap or
allocation fails, replay records a memory failure and moves to the next plan.
SFT uses two warmups and five synchronized steps
from identical state and checks the loss, gradient norm, and all 322 adapter
B matrices. Inference uses three warmups and five synchronized requests and
checks the generated token IDs for range and consistency across repeats.
Its timing includes both prefill and generation.

## CSV

Run the analyzer on the shared run or on a copy with the local measurements.
To add the local one- and two-GPU measurements to the shared run, copy back just the replay
outputs from the local host:

```bash
rsync -a --prune-empty-dirs --include='*/' --include='replay.json' \
  --include='replay-*/***' --exclude='*' \
  /local/gemma-run/2/ cluster-login:/shared/gemma-run/2/
rsync -a /local/gemma-run/1/ cluster-login:/shared/gemma-run/1/
```

The analyzer emits explicit rows for pending trials, missing plans, memory failures, and completed replays.

```bash
python analyze.py /path/to/run --output /path/to/results.csv
```

The output includes workload, prompt and generated-token counts, seeds,
mesh, solver and arm, checkpoint and return rows, exact objective, memory,
and all GPU timing samples. SFT rows include the loss and gradient norm.
Inference rows include generated tokens per second for the full request.
The one-GPU baseline has no solver objective. Solver and GPU timings use
separate clocks.

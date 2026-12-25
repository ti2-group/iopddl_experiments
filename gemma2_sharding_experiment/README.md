# Gemma 2 27B sharding experiment

Compare the default node-penalty IOPDDL solver with XLA's native request CP-SAT path on one frozen INT8 Gemma 2 27B LoRA SFT update. The checkpoint uses the Gemma 2 27B architecture and bitsandbytes row-wise INT8 storage. The step uses BF16 computation, rank-16 adapters, two microbatches of two 128-token sequences, and AdamW.

| Mesh | Placement | Solver cap per GPU | Replay cap per GPU |
|---|---|---:|---:|
| 2 | Two RTX A6000s, rubrecht | 43 GiB | 51,527,024,640 bytes |
| 1 × 4 | Four V100-SXM2-16GB GPUs, Ara node292 | 14 GiB | 14 GiB |
| 2 × 4 | Eight V100-SXM2-16GB GPUs, Ara node290 | 14 GiB | 14 GiB |

Each mesh has untied and exact-crosscut arms, with seeds 1–10 for each solver. IOPDDL uses eight forks and a 300-second limit. CP-SAT uses eight workers and a single 3,600-second search per seed. Its 300-, 1,800-, and 3,600-second checkpoints use the earliest publication of the lowest exact feasible graph objective by that cutoff. The distinct solver return is recorded and replayed separately. Exact crosscuts are regenerated from each wheel export and its corresponding HLO.

## Set up the environment

Use Python 3.12 and the five pinned CUDA 12 wheels from [Actions run 51762433889](https://github.com/ti2-group/jax-iopddl/actions/runs/51762433889). Install with uv. The bootstrap script checks all five artifact ZIP digests, extracts the wheels into the local wheelhouse, syncs the repository’s locked `gemma2` dependency group, and installs the extracted wheels with `uv pip install --require-hashes`. It needs an authenticated `gh` with read access only when a ZIP is missing. Keep the ZIP archive directory for installations after Actions retention expires.

```bash
module load intel/python/2025.0.0 nvidia/cuda/12.4.0
bash install_wheels.sh /path/to/venv /path/to/wheel-archives
```

The top-level `pyproject.toml` and `uv.lock` manage the `gemma2` runtime group, including NCCL 2.21.5. The ordinary repo setup excludes this group. The five wheel hashes are in `wheel-requirements.txt`. GitHub serves the wheels inside authenticated ZIP artifacts, and uv checks local wheel sources even for excluded groups, so the bootstrap installs these five wheels after the locked sync. To update the environment, update the wheel and ZIP hashes for the new build and run `uv lock` at the root if runtime dependencies change.

The published wheel supplies IOPDDL and runs all GPU measurements. Build the CPU-side request capture and seeded driver from the exact same source commit. The capture writes the integer-priced request just before XLA invokes its request builder. The driver uses that same builder and OR-Tools 9.12 with a callback to record complete strategy vectors. Its search clock starts immediately before `SatSolveProto`. The wheel and capture exports must be byte-identical for each arm. The tool build modifies its own prepared source tree and installs the capture plugin in a separate directory.

```bash
git clone git@github.com:ti2-group/jax-iopddl.git /path/to/jax-iopddl
git -C /path/to/jax-iopddl checkout 754d36fbe6c7543fd922b4bec55519d6069b096c
uv venv --python 3.12 /path/to/build-venv
source /path/to/build-venv/bin/activate
uv pip install -r /path/to/jax-iopddl/requirements-tools.txt
BAZEL=/path/to/bazel bash build_request_tools.sh /path/to/jax-iopddl /path/to/request-build
```

Use the Bazel version listed in the JAX source tree. Building the capture plugin can take substantially longer than building the CPU driver.

The model input is a local checkpoint with `config.json` and the safetensors weights and index. Use the same frozen checkpoint on both machines. The CSV run records use the bundled topology targets and measured per-topology calibration. The files `mesh-*.pbtxt` record the CUDA target and `calibration-*.sh` records the cost constants. These inputs are specific to the three listed placements.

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

# Scaling Intra-Operator Parallelism for Distributed Deep Learning

[Reproduce the paper](REPRODUCING.md) · [Median costs](results/medians.csv) · [Normalized scores](results/scores.csv) · [Lower bounds and gaps](results/gaps.csv)

## Requirements

Run the CPU experiments on Linux x86-64 with glibc 2.28 or newer,
CPython 3.12 and [uv](https://docs.astral.sh/uv/getting-started/installation/).
The [jax-iopddl rc11 release](https://github.com/ti2-group/jax-iopddl/releases/tag/v0.1.0-rc.11)
provides the `iopddl` solver, native `jax-iopddl-contest` runner and
`_toulbar` lower-bound extension in one wheel. The [solver source](https://github.com/ti2-group/jax-iopddl/tree/v0.1.0-rc.11)
and build instructions live in that repository.

From the experiment repository root, run

```bash
bash setup-wheel.sh
source .venv-cpu/bin/activate
python test-wheel.py
python lower_bounds/run.py --show
```

[setup-wheel.sh](setup-wheel.sh) installs the locked release in `.venv-cpu`, verifies its executables
and extension, and records the solver checksums. The CPU setup skips the
JAX runtime and CUDA. The `iopddl` executable is fully static.
`jax-iopddl-contest` uses the system C++ runtime, and both it and the
Python extension use glibc. No external Toulbar2 or OpenMP installation
is needed. The separate Python OR-Tools dependency supplies
CP-SAT for lower bounds. Use the activated environment's `python` for the
commands below. Rerunning setup updates the environment from [`uv.lock`](uv.lock).

[Gemma GPU replay](gemma2_sharding_experiment/README.md) uses a separate
environment with the matching Alice rc12 JAX, jaxlib, solver and CUDA 12 wheels. External contest competitors use their own upstream
implementations. For plotting, run `uv sync --locked --extra plots` and
install LaTeX.

## Experiments

Every IOPDDL run starts with a 12-second inner budget. The solver can
extend an active search in five-second slices. The [paired node/bundle
comparison](lagrange_baseline_experiment/results/per_run.csv) and
[node/global ablation](convergence_and_ablation_experiment/README.md)
are separate measurements. The latter supplies the verified starting
plans for the lower-bound calculations.

The organizers' competition results are in [`iopddl_final_results.csv`](iopddl_final_results.csv).
After activating the CPU environment, download and unpack
[Google's 25 benchmark instances](https://github.com/google/iopddl/tree/8a61c4359c5a330a04c8ef1780402cc254d28f29/benchmarks)
from the repository root.

```bash
python download-benchmarks.py
```

[download-benchmarks.py](download-benchmarks.py) verifies the uncompressed SHA-256 digests in [`lower_bounds/config.json`](lower_bounds/config.json)
and places both `.json` and `.json.gz` files in `../benchmarks/` (about 4.7 GiB).
It reuses valid inputs and stops on a checksum mismatch without overwriting existing files.
The solver reads the JSON files directly. The paired trial runner uses the gzip copies.

### Adaptive node penalties and Lagrangian bundle baseline

`lagrange_baseline_experiment` contains the comparison between the
adaptive node-penalty method and the Lagrangian proximal-bundle baseline. 

See [`lagrange_baseline_experiment/README.md`](lagrange_baseline_experiment/README.md) for reproduction instructions.

### Convergence, ablation, and contest solver runs

[Reproduction instructions](convergence_and_ablation_experiment/README.md) · [Competitor trials](convergence_and_ablation_experiment/data/competitor_trials.csv) · [OpenXLA trials](convergence_and_ablation_experiment/data/xla_trials.csv)

This directory contains the convergence and ablation experiments and the
CPU cluster runs for the four competitor implementations and native OpenXLA
with OR-Tools 9.12.

### Gemma 2 27B sharding and GPU replay

The [Gemma 2 experiment](gemma2_sharding_experiment/README.md) compares
IOPDDL and native XLA CP-SAT for SFT and Alice-prompt inference on four and
eight V100 GPUs. The initial evaluation uses three seeds per workload and
solver. It includes a locked wheel installer, frozen calibration files,
Slurm planning and [measured results with swarm plots](gemma2_sharding_experiment/results/alice/README.md).

### Crosscut analysis

[Tables S10 and S11](crosscuts/results/tables.md) compare node matching,
node and resharding matching, and oracle grouping across four benchmark
pairs. Run [`uv run --locked crosscuts/report.py`](crosscuts/report.py) to regenerate the tables
from the ten-seed convergence logs and certified bounds. See the
[reproduction instructions](crosscuts/README.md) for fresh runs on Slurm.

### Lower bounds

[Results](lower_bounds/bounds.csv) · [Settings by instance](lower_bounds/config.json) · [Logs](lower_bounds/logs)

The first 25 entries of [`lower_bounds/config.json`](lower_bounds/config.json) list the solver and
settings for A–Y, you can display them with the show flag:

```bash
python lower_bounds/run.py --show
python lower_bounds/run.py --show B J Y
```

and run them with:

```bash
python lower_bounds/run.py J
python lower_bounds/run.py B G M
python lower_bounds/run.py --all
```

Each instance got one hour including input validation, model construction
and search. For a short test, add `--seconds 60`. Set `--benchmarks DIR`
or `IOPDDL_BENCHMARK_DIR` to change the input directory. New logs go to
`lower_bounds/runs/`. Use `--output DIR` to keep repetitions separate.

#### Running on Slurm

Run the Python launcher from the repository root on the submission host.
The compute nodes need access to the same checkout, Python environment,
benchmark files and output directory.

```bash
python lower_bounds/run.py --all --slurm
```

The launcher groups instances by resource request. With the published settings,
each CP-SAT task requests 24 CPUs and 64 GiB, and each Toulbar2 task requests
one CPU and 32 GiB. The default Slurm time limit is 65 minutes, including
five minutes for startup and cleanup outside the one-hour experiment budget.

After the jobs finish, run [`python lower_bounds/run.py --summary`](lower_bounds/run.py)
with the same `--output` directory to collect the logs into `bounds.csv`.

#### Settings and starting plans

* `instances` holds one entry per benchmark. `plan_seed` identifies the
  archived node-penalty run. `solver_seed` is the seed passed to the bound
  solver. CP-SAT uses 24 workers. Each Toulbar2 solve uses one process.
* `inputs` stores the expected cost and SHA-256 digests of the benchmark
  and starting vector. The runner reads the last strategy vector from
  `convergence_and_ablation_experiment/s{plan_seed}/{instance}_solver.out`.
  It verifies both digests, recomputes the original integer cost and checks
  peak memory. Keep those committed logs intact. The starting vector is the
  cheapest validated in-budget solution from ten CPU runs, with ties
  broken by the smallest seed.
* `prices` holds the sparse fixed-point multipliers as pairs of interval
  index and nonnegative weight with denominator 2^48. Missing prices are zero.
  No archived lower bound enters the solve.

[CP-SAT](lower_bounds/cp_sat.py) uses OR-Tools 9.12.4544 with row and column
marginal equalities on the edge variables and segment-tree memory constraints
in bytes. The starting plan supplies a partial hint and an inclusive cutoff.

[Toulbar2](https://github.com/ti2-group/jax-iopddl/blob/v0.1.0-rc.11/bounds/toulbar.cpp) runs the selected mode on one fixed
relaxation. `hard_rows` indexes intervals between consecutive sorted
lifetime endpoints, starting at zero. Other rows contribute prices to the
node costs. We round these penalties down and subtract the floor of capacity
times the sum of prices from each dual bound. The upper bound is recomputed
with the same prices. Solving this relaxation alone does not certify the
original optimum.

| Mode | Instances | Settings |
|---|---|---|
| `trws` | B, G, T | TRW-S, up to 500 iterations for B and G or 10,000 for T |
| `chain` | Y | TRW-S with chain ordering, up to 2,000 iterations |
| `vac` | K, L, N, O, R, S, U, X | Root VAC, preprocessing threshold 1 |
| `triangle` | M, W | Triangle preprocessing with parameter 64 |

#### Reading the results

The CSV reports the time to the last improving bound (`bound_s`), total
elapsed time (`runtime_s`), and the cutoff (`limit_s`), all in seconds.
Only bounds observed within the cutoff count. Shutdown can take longer.
The logs record the initial upper bound, successive dual improvements and
the final result. `seed` identifies the starting plan. Solver seeds are
separate. Parallel search and wall-clock limits can cause variation.

The published runs used Intel Xeon Platinum 8360Y CPUs. Peak RSS
is in MiB. `slurm` denotes the original job step's sampled MaxRSS. Slurm
missed six short runs (A, B, C, G, M and P). Their `replay` values come
from separate runs on the same CPU cluster using the released driver. Their bound and timing
columns still refer to the original jobs. New runs measure peak process
RSS with `getrusage`.

## Solver

See the [C++ driver](https://github.com/ti2-group/jax-iopddl/blob/v0.1.0-rc.11/main.cpp)
and [native XLA integration](https://github.com/ti2-group/jax-iopddl/tree/v0.1.0-rc.11/integrations/contest).
From the activated CPU environment, try the example with the default
adaptive node penalties, the global ablation and the bundle method.

```bash
graph=convergence_and_ablation_experiment/xla/example.json
iopddl "$graph" 5 -s 42 -j 4
iopddl "$graph" 5 -s 42 -j 4 -w global
iopddl "$graph" 5 -s 42 -j 4 -m bundle
iopddl -h
```

The Docker image installs the same locked wheel. Build from the repository root.

```bash
docker build --platform linux/amd64 -t iopddl-solver .
docker run --rm --platform linux/amd64 -v "$PWD:/data:ro" iopddl-solver /data/convergence_and_ablation_experiment/xla/example.json 5
```

## Plots
Use [reproduce.py](reproduce.py) for the paper figures and tables. The exploratory notebook is in [`plots.ipynb`](plots.ipynb).

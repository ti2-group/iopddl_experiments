# Scaling Intra-Operator Parallelism for Distributed Deep Learning

## Requirements

For the combined CPU experiments use Linux x86-64, CPython 3.12 and
[uv](https://docs.astral.sh/uv/getting-started/installation/). From the
repository root, install the [jax-iopddl wheel](https://github.com/ti2-group/jax-iopddl)
once in a separate environment.

```bash
bash setup-wheel.sh /path/to/jax_iopddl-0.1.0rc10-cp312-cp312-manylinux_2_28_x86_64.whl
source .venv-cpu/bin/activate
python test-wheel.py
python lower_bounds/run.py --show
```

This installs both solver executables and the `_toulbar` extension from
one wheel, plus Python OR-Tools 9.12.4544 for the independent CP-SAT
lower bounds. The setup checks each component and records the binary
checksums. Run the scripts with this environment's `python`. Use a fresh
checkout to switch wheels. Keep `iopddl-toulbar` out of this environment
because both distributions provide the same Python module.

The locked standalone setup (`uv sync --locked`), plotting notebook
(`uv sync --locked --extra plots` and LaTeX) and Gemma GPU environment
remain available separately. The contest competitor programs still
require their own upstream builds.

## Experiments

The organizers' competition results are in `iopddl_final_results.csv`.
Download the [benchmark instances](https://github.com/google/iopddl/tree/main/benchmarks)
to `../benchmarks` alongside this repository. For example, from the repository root

```bash
curl -fL https://github.com/google/iopddl/archive/refs/heads/main.zip -o iopddl-main.zip
unzip iopddl-main.zip 'iopddl-main/benchmarks/*'
mv iopddl-main/benchmarks ../benchmarks
```

The lower-bound runner reads JSON, gzip and zstd files directly. The other
experiments may require decompressed JSON.

### Adaptive node penalties and Lagrangian bundle baseline

`lagrange_baseline_experiment` contains the comparison between the
adaptive node-penalty method and the Lagrangian proximal-bundle baseline. 

See `lagrange_baseline_experiment/README.md` for reproduction instructions.

### Convergence, ablation, and contest solver runs

[Reproduction instructions](convergence_and_ablation_experiment/README.md) · [Competitor trials](convergence_and_ablation_experiment/data/competitor_trials.csv) · [OpenXLA trials](convergence_and_ablation_experiment/data/xla_trials.csv)

This directory contains the convergence and ablation experiments and the
Draco runs for the four competitor implementations and both OpenXLA variants.

### Gemma 2 27B sharding and GPU replay

The [Gemma 2 experiment](gemma2_sharding_experiment/README.md) compares
IOPDDL and native XLA CP-SAT for SFT and inference across three GPU meshes,
with ten seeds per solver and crosscut setting and a one-GPU inference baseline. It includes Ara Slurm jobs and CSV analysis.

### Crosscut analysis

[Tables S10 and S11](crosscuts/results/tables.md) compare node matching,
node and resharding matching, and oracle grouping across four benchmark
pairs. Run `uv run --locked crosscuts/report.py` to regenerate the tables
from the ten-seed convergence logs and certified bounds. See the
[reproduction instructions](crosscuts/README.md) for fresh runs on Slurm.

### Lower bounds

[Results](lower_bounds/bounds.csv) · [Settings by instance](lower_bounds/config.json) · [Logs](lower_bounds/logs)

The first 25 entries of `lower_bounds/config.json` list the solver and
settings for A–Y, you can display them with the show flag:

```bash
uv run --locked lower_bounds/run.py --show
uv run --locked lower_bounds/run.py --show B J Y
```

and run them with:

```bash
uv run --locked lower_bounds/run.py J
uv run --locked lower_bounds/run.py B G M
uv run --locked lower_bounds/run.py --all
```

Each instance got one hour including input validation, model construction
and search. For a short test, add `--seconds 60`. Set `--benchmarks DIR`
or `IOPDDL_BENCHMARK_DIR` to change the input directory. New logs go to
`lower_bounds/runs/`. Use `--output DIR` to keep repetitions separate.

#### Toulbar2 installation

With the combined wheel installed, use `.venv-cpu/bin/python lower_bounds/run.py B`
or `.venv-cpu/bin/python lower_bounds/run.py --all --slurm`. This uses the
extension in the same environment as the solvers. The commands using
`uv run --locked` in this section refer to the standalone alternative.

#### Standalone extension for other platforms

Run `uv sync --locked` from the repository root. On CPython 3.12 and 3.13
for Linux (glibc 2.26+) and macOS (12+), uv installs the matching x86-64
or ARM64 [Toulbar2 wheel](https://github.com/ti2-group/iopddl_experiments/releases/tag/toulbar-v0.1.0).
The release index is used only for `iopddl-toulbar`. The wheel includes
the solver, so no standalone executable or compiler is needed.

The runner prefers the installed wheel over an existing local build.
To build and use the bundled source explicitly, run
`uv run --locked lower_bounds/run.py --build B`. This requires CMake 3.18+,
Python development headers and a C++20 compiler. If neither a wheel nor a
local extension is installed, the runner builds it before starting the timer.
To skip downloading the wheel for a source-only setup, use
`uv sync --locked --no-install-package iopddl-toulbar` and
`uv run --no-sync lower_bounds/run.py B`.

#### Running on Slurm

Run the Python launcher from the repository root on the submission host.
The compute nodes need access to the same checkout, Python environment,
benchmark files and output directory.

```bash
uv run --locked lower_bounds/run.py --all --slurm
```

The launcher groups instances by resource request. With the published settings,
each CP-SAT task requests 24 CPUs and 64 GiB, and each Toulbar2 task requests
one CPU and 32 GiB. The default Slurm time limit is 65 minutes, including
five minutes for startup and cleanup outside the one-hour experiment budget.

After the jobs finish, run `uv run --locked lower_bounds/run.py --summary`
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
  cheapest validated in-budget solution from ten Draco runs, with ties
  broken by the smallest seed.
* `prices` holds the sparse fixed-point multipliers as pairs of interval
  index and nonnegative weight with denominator 2^48. Missing prices are zero.
  No archived lower bound enters the solve.

[CP-SAT](lower_bounds/cp_sat.py) uses OR-Tools 9.12.4544 with row and column
marginal equalities on the edge variables and segment-tree memory constraints
in bytes. The starting plan supplies a partial hint and an inclusive cutoff.

[Toulbar2](lower_bounds/toulbar.cpp) runs the selected mode on one fixed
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

The published runs used Intel Xeon Platinum 8360Y CPUs on Draco. Peak RSS
is in MiB. `slurm` denotes the original job step's sampled MaxRSS. Slurm
missed six short runs (A, B, C, G, M and P). Their `replay` values come
from separate Draco runs using the released driver. Their bound and timing
columns still refer to the original jobs. New runs measure peak process
RSS with `getrusage`.

## Solver

The source of the solver is in the `solver` folder, it includes another README.md with instructions on how to compile and run it. The solver is a C++ implementation of the algorithm described in the paper. 

The solver is accessible via a Dockerfile that builds and runs it efficiently. Build the Docker image in the supplement folder using:

```bash
docker build -t iopddl-solver .
```

### Solver Command-Line Usage

The solver binary (`iopddl`) accepts an input problem in JSON format, a timeout, and several optional parameters for advanced control.

**Usage:**
```sh
./iopddl <input_file_path> <timeout_in_seconds> [options]
```

**Positional Arguments:**
- `<input_file_path>`: Path to the input JSON file describing the problem instance.
- `<timeout_in_seconds>`: Timeout duration in seconds for the solver.

**Options:**
- `-h`        Show this help message and exit.
- `-s <seed>`    Set the random seed value (default: 1).
- `-t <timeoutWCSP>` Set the timeout in seconds for the internal WCSP solver (default: 12).
- `-j <numForks>`  Set the number of forks for parallelism (default: 8).
- `-q`        Quiet mode (do not print node strategies).


The initial inner timeout defaults to 12 CPU seconds on all instances. The solver extends an active Toulbar search in up to five-second slices when workers still need results and time remains.

**Example:**
```sh
./iopddl example.json 60 -s 42 -t 10 -j 4 -q
```

**Docker Example with Mounted Input:**
```sh
docker run --rm -v $(pwd):/data iopddl-solver /data/example.json 60 -s 42 -t 10 -j 4 -q
```
This command mounts the current directory into the container, allowing the solver to access input files.


## Plots
The code to generate the plots is in `plots.ipynb`
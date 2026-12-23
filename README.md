# Scaling Intra-Operator Parallelism for Distributed Deep Learning

## Requirements

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run
`uv sync --locked` from the repository root. For the plotting notebook, also
install LaTeX and run `uv sync --locked --extra plots`.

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

`lagrange_baseline_experiment` contains the  comparison between the
adaptive node-penalty method and the Lagrangian proximal-bundle baseline. 

See `lagrange_baseline_experiment/README.md` for reproduction instructions.

### Comparison with XLA

This uses the data supplied by the contest organizers and the median scores for
V and W obtained in the convergence experiments with the fixed solver.

### Convergence and ablation

The files are in `convergence_and_ablation_experiment`. All experiments use ten
seeds per instance. To run the node-specific penalty experiments:

```bash
bash convergence_and_ablation_experiment/convergence_and_ablation.sh
```

To run the global-penalty comparison:

```bash
bash convergence_and_ablation_experiment/convergence_global_penalty.sh
```

The directory includes solver logs, parsing scripts, and parsed data.

### Lower bounds

[Results for A–Y](lower_bounds/bounds.csv) · [Per-instance logs](lower_bounds/logs)

Run one benchmark by letter. The runner picks the recorded solver and
configuration. The default budget is one hour per instance, including
reading, validation, model construction and search. Compilation is separate.

```bash
uv run --locked lower_bounds/run.py J
```

For the Toulbar2 instances, compile once using CMake 3.18+, a C++20 compiler,
Python development headers and OpenMP. On macOS, install Homebrew libomp.
The build uses the source already in `solver/toulbar`.

```bash
uv run --locked lower_bounds/run.py --build
uv run --locked lower_bounds/run.py B G M
uv run --locked lower_bounds/run.py --all
```

Set `--benchmarks DIR` or `IOPDDL_BENCHMARK_DIR` to change the input directory.
For a short test, add `--seconds 60`. New logs go to `lower_bounds/runs/`.
Use `--output DIR` to keep different repetitions separate. A local `--all`
also writes a CSV. To submit the same runs to Slurm, build on the target
system and use the following commands. Run the summary after the arrays finish.

```bash
uv run --locked lower_bounds/run.py --all --slurm
uv run --locked lower_bounds/run.py --summary
```

The Slurm launcher separates the 24-core CP-SAT tasks from the single-core
Toulbar2 tasks. It uses the current Python environment on the compute nodes.
You can set `SBATCH_PARTITION` and `SBATCH_CONSTRAINT` for your cluster.

#### Model and inputs

[solutions.json](lower_bounds/solutions.json) contains the node-penalty plan
and its seed for each instance. The plan is the cheapest validated in-budget
solution from ten Draco runs, with ties broken by the smallest seed. The
runner checks the original input digest, integer cost and peak memory before
using the plan as an upper bound. The file also holds the solver choice and,
for Toulbar2, its fixed settings. No archived lower bound enters the solve.

* [CP-SAT](lower_bounds/cp_sat.py) uses OR-Tools 9.12.4544 with 24 workers
  and seed 1. Each edge has row and column marginal equalities. A segment
  tree enforces the memory limit in integer bytes. The seed plan supplies
  a partial hint and an inclusive cost cutoff.
* [Toulbar2](lower_bounds/toulbar.cpp) runs one fixed relaxation. Hard rows
  are indexed by consecutive pairs of sorted lifetime endpoints. Each
  remaining price is stored as an interval index and a nonnegative integer
  weight with denominator 2^48. We round each node's additional cost down,
  then subtract the floor of capacity times the sum of prices from each
  dual bound. The upper bound is recomputed with the same priced costs.
  A solved relaxation alone does not certify the full problem.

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


The internal solver timeout is the only tunable hyperparameter and may need to be increased for large instances.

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
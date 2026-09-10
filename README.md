# Scaling Intra-Operator Parallelism for Distributed Deep Learning

## Requirements

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run:

```bash
uv sync
```

The plotting dependencies additionally require LaTeX and `uv sync --all-groups`.
Run Python programs in the environment with `uv run <script.py>`.

## Experiments

The competition results provided by the organizers are in the `iopddl_final_results.csv` file, which includes the scores for XLA.

The [benchmark instances](https://github.com/google/iopddl/tree/main/benchmarks) need to be downloaded into a benchmarks folder on the same level as this folder. The benchmarks are not included in this repository due to their size. You can do that with the following commands:

```
wget https://github.com/google/iopddl/archive/refs/heads/main.zip
unzip main.zip
mv iopddl-main/benchmarks/ ./
gzip -d benchmarks/*
rm -r main.zip iopddl-main/
```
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

The scripts in `lower_bounds` primarily use ToulBar2. Run its Lagrangian
gradient-ascent calculation with:

```bash
uv run lower_bounds/toulbar_lagrange.py
```

The Gurobi variants require an academic or commercial Gurobi license:

```bash
uv run lower_bounds/gurobi.py
uv run lower_bounds/gurobi_lagrange.py
```

The benchmark can be selected via the Slurm environment or passed as a command
line argument where supported.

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
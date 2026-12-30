# Native OpenXLA on Draco

## Run the OR-Tools 9.12 comparison

Use Linux x86-64, CPython 3.12, uv, Slurm, zstd, GNU time and timeout.
One [jax-iopddl 0.1.0rc9 wheel](https://github.com/ti2-group/jax-iopddl/tree/15428adc01a7fb3004eae752ff84e1734b3f4d9d/integrations/contest)
supplies both CPU executables. Use the same wheel
for [Crosscuts](../../crosscuts/README.md). No GPU, local XLA checkout,
Bazel build or JAX runtime is needed to run the contest executables.

Run these commands from this directory in a fresh checkout. Supply the
wheel and the original compressed benchmarks. The Draco build uses the
unchanged rc8 static solver with SHA-256
`586d1c4fc634cbc3235d54c68ad6a74704204aeb8597ecd1fea2d706f72c3d4c`.
The tested wheel has SHA-256
`18e2aefffe14669c7b76561ccf28c9eae18c61af54eceb34445b0e06007709cc`.
Locally rebuilt wheels may have a different digest. Skip setup if Crosscuts already installed the wheel here.

```bash
export PYTHON=$(command -v python3.12)
export BENCHMARKS=/absolute/path/to/benchmarks
bash setup.sh /path/to/jax_iopddl-0.1.0rc9-cp312-cp312-linux_x86_64.whl
manifest=$PWD/benchmarks.sha256
(cd "$BENCHMARKS" && sha256sum -c "$manifest")
"$PYTHON" -B -m unittest -v test_design
smoke=$(sbatch --parsable --wait -J xla-check -t 00:05:00 -o check-%j.log run.slurm smoke)
bash submit.sh "${smoke%%;*}"
```

The smoke test checks two seeds on small graphs against exhaustive
enumeration. The submission script checks the executable digest against
the successful smoke job. It launches only the 250 native trials. Each
uses eight physical cores on an exclusive Intel Xeon Platinum 8360Y node.
At most three trials run concurrently. No hint or cutoff enters the model.

| Instances | Backend limit in seconds |
|---|---:|
| A–E | 60 |
| F–J | 120 |
| K–O | 180 |
| P–T | 240 |
| U–Y | 300 |

Each group of 25 tasks covers A–Y once. The ten seeds in array order are
1, 43, 1457, 789, 2468, 3579, 9876, 5432, 6543 and 8765. The runner uses
the original XLA problem formulation with native memory reduction. It
measures time from process launch and from just before exporting the
MPSolver model to CP-SAT. The observer records intermediate strategies
during one continuous search. After the process returns, the [integer
evaluator](../../lower_bounds/run.py) verifies the byte cap and original
costs. Set `VALIDATOR` to an existing LENS validator to cross-check scores.

The report job runs after the array finishes, even if a trial fails.
Outputs default to `output/ortools-9.12`. Set `IOPDDL_XLA_OUT` to a new
absolute directory for another campaign. To rebuild the report use
`python3.12 -B report.py --native-only`.

## Archived comparison with OR-Tools 9.11

The [archived trials](../data/xla_trials.csv) include two sets of 250
processes. Segment-tree runs used twice the native budget, recording both
deadlines from a single search. The 9.12 campaign excludes that arm.
[The original build and scripts](https://github.com/ti2-group/iopddl_experiments/tree/ccec8a9d6515da74f0ebde2c7079faa7d7d6e589/convergence_and_ablation_experiment/xla)
remain available for reproduction. To regenerate both historical reports
without running a solver, use an empty directory.

```bash
export IOPDDL_XLA_OUT=/absolute/path/to/archive-output
mkdir -p "$IOPDDL_XLA_OUT"
tar -xzf ../data/xla-native-logs.tar.gz -C "$IOPDDL_XLA_OUT"
tar -xzf ../data/xla-segment-logs.tar.gz -C "$IOPDDL_XLA_OUT"
python3.12 -B report.py
```

## Reading the outputs

* `runs/<arm>/<instance>/<seed>/` contains launch metadata, the solver log,
  GNU time peak RSS, process metadata, compressed observer vectors, scored
  events, the returned plan if any, and validated deadline vectors. Peak
  RSS covers construction and solve. The separate cgroup metric also includes
  cache and launcher overhead. Each is flagged at strictly greater than 32 GiB.
* [`xla_trials.csv`](../data/xla_trials.csv) lists all 500 expected trials with solver
  status, budgets, timings, and validated checkpoint costs. `MISSING_RESULT` marks
  trials without a final `result.json`. Available timing and memory measurements
  from partial runs are retained. Empty costs mean no validated cost was recorded
  for that checkpoint.
* [`xla_comparison.csv`](../data/xla_comparison.csv) has 25 × 3 × 2 rows. The median requires ten clean
  trials, treats missing feasible solutions as infinity, and stays blank
  unless at least six found a solution. Counts and partial best costs remain
  available. `within_one_percent` counts solutions at most 1.01 times the
  historical node-penalty median from [`xla_reference.csv`](../data/xla_reference.csv),
  which retains the instance, budget, and median from the archived S6 table
  dated 2026-12-22. `lower_bound` and `lower_bound_solver` come from the
  one-hour CP-SAT and Toulbar2 runs in [`lower_bounds/bounds.csv`](../../lower_bounds/bounds.csv).
  The same bound is shown for each checkpoint of an instance.
* A CP-SAT OPTIMAL status applies to the converted model. For the contest,
  use the validated cost at the requested deadline. A 2× run's final solver
  status does not establish optimality at the 1× checkpoint.

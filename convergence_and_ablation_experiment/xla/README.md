# Native OpenXLA on a CPU cluster

## Run the OR-Tools 9.12 comparison

Use Linux x86-64, CPython 3.12, uv, Slurm, zstd, GNU time and timeout.
One [jax-iopddl 0.1.0rc11 wheel](https://github.com/ti2-group/jax-iopddl/tree/v0.1.0-rc.11/integrations/contest)
supplies both CPU executables. Use the same wheel
for the other CPU experiments. No GPU, local XLA checkout,
Bazel build or JAX runtime is needed to run the contest executables.

Run these commands from this directory. The setup wrapper checks the
root CPU environment or installs it if missing. Use a fresh output directory for each campaign.

```bash
bash setup.sh
export PYTHON="$PWD/../../.venv-cpu/bin/python"
export BENCHMARKS=/absolute/path/to/benchmarks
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
The script defaults to three concurrent trials. The cap was raised to ten
during the recorded campaign. No hint or cutoff enters the model.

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
absolute directory for another campaign. To rebuild the report from an
existing output directory, run `python3.12 -B report.py`.

## Reproduce the archived results

The [250 trials](../data/xla_trials.csv) used the same native contest
executable as the Crosscut runs. The binary reports CP-SAT 9.12.9999
and matches the rc11 wheel's executable (SHA-256
`d97708d45c6f8ad7551947a1712d4c0aa905b8ac215c72c11aa3838ed34ea333`).

In 137 trials a validated assignment arrived by the process deadline,
giving 14 instances with a finite ten-seed median. The solve clock
excludes setup and counts 138 trials. On W, seed 1 first returned a
valid candidate 303.33 seconds after launch and 288.41 seconds after
the solve clock started. The paper uses the process deadline.

To reproduce the two CSV files from this directory without running XLA,
extract the archive into an empty output directory.

```bash
export IOPDDL_XLA_OUT=$(mktemp -d)
tar -xzf ../data/xla-native-logs.tar.gz -C "$IOPDDL_XLA_OUT"
python3.12 -B report.py
cmp "$IOPDDL_XLA_OUT/trials.csv" ../data/xla_trials.csv
cmp "$IOPDDL_XLA_OUT/comparison.csv" ../data/xla_comparison.csv
```

## Reading the outputs

* `runs/native/<instance>/<seed>/` contains launch metadata, the solver log,
  GNU time peak RSS, process metadata, compressed observer vectors, scored
  events, the returned plan if any, and validated deadline vectors. Peak
  RSS covers construction and solve. The separate cgroup metric also includes
  cache and launcher overhead. Each is flagged at strictly greater than 32 GiB.
* [`xla_trials.csv`](../data/xla_trials.csv) lists all 250 expected trials with solver
  status, budgets, timings, and validated checkpoint costs. `MISSING_RESULT` marks
  trials without a final `result.json`. Available timing and memory measurements
  from partial runs are retained. Empty costs mean no validated cost was recorded
  for that checkpoint.
* [`xla_comparison.csv`](../data/xla_comparison.csv) has 50 rows, one per instance and clock. The median requires ten clean
  trials, treats missing feasible solutions as infinity, and stays blank
  unless at least six found a solution. Counts and partial best costs remain
  available. `within_one_percent` counts solutions at most 1.01 times the
  historical node-penalty median from [`xla_reference.csv`](../data/xla_reference.csv),
  which retains the S6 reference for the other instances and uses the
  [12-second node median for W](../../lagrange_baseline_experiment/results/per_instance.csv).
  `lower_bound` and `lower_bound_solver` come from the
  one-hour CP-SAT and Toulbar2 runs in [`lower_bounds/bounds.csv`](../../lower_bounds/bounds.csv).
  The same bound is shown for each checkpoint of an instance.
* A CP-SAT OPTIMAL status applies to the converted model. For the contest,
  use the validated cost at the requested deadline.

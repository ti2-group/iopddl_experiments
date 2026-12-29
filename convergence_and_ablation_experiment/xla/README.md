# Native OpenXLA memory comparison on Draco

The experiment runs the C++ `FormulateAndSolveMIPFromProblem` implementation from
[OpenXLA 1975d22](https://github.com/openxla/xla/commit/1975d22b488a0c4c68f4c65463a5f12591d79505).
Its pinned MPSolver backend reports CP-SAT v9.11.9999. The baseline uses
`MemoryTermReducer` and `AddMemoryTerms`. The second arm replaces only that
block with a segment tree. Both use the native follower and alias rules, edge
variables, objective, normalization to 1,000,000 memory units and continuous
memory auxiliaries. The segment formulation is experimental. It requires a
positive cap when one is present and hard constraints, as in these benchmarks.

Each nonempty half-open lifetime is decomposed into disjoint tree segments.
An occupied internal segment carries at least its local usage plus its nearest
occupied ancestor's usage and is bounded above by the cap. Leaves enforce
the cap directly. For any time, its path counts each live node once. With
nonnegative usage, exact prefix sums witness feasibility whenever the original
capacity holds. MPSolver's floating point conversion can introduce rounding.
The independent contest evaluator checks every candidate against the original
byte limit and recomputes integer cost. Invalid vectors are never scored.

## Design

| A–Y block | Native seconds | Segment seconds | Segment checkpoints |
|---|---:|---:|---|
| A–E | 60 | 120 | 60, 120 |
| F–J | 120 | 240 | 120, 240 |
| K–O | 180 | 360 | 180, 360 |
| P–T | 240 | 480 | 240, 480 |
| U–Y | 300 | 600 | 300, 600 |

Each arm has 250 fresh processes. Seeds in array order are 1, 43, 1457,
789, 2468, 3579, 9876, 5432, 6543 and 8765. Every set of 25 tasks covers
each instance once. `run.trial(task)` maps Slurm indices to instance and seed.
Both arms use eight physical cores per exclusive Intel Xeon Platinum 8360Y
node, full allocatable RAM and eight CP-SAT workers (upstream defaults to 32).
Three native and five segment trials can run simultaneously. Parallel search
can vary between reruns of a seed. No reference solution or cutoff enters
the model. The segment 1× result is an observation within a 2× run.

The primary clock starts just before MPSolver::Solve. Reading JSON and building
the XLA model are excluded. MPSolver conversion, presolve and search count
toward the deadline. We also score process elapsed time, including setup.
Benchmark decompression and validation are outside both clocks. The watchdog
allows 900 extra seconds for setup and cleanup, with a 35-minute Slurm limit.
Neither grants any extra scoring time. Monotonic callback times and strategy
vectors are flushed to disk throughout each run. After return the runner
validates them, compresses them and saves the best feasible vector at each
deadline. The final returned vector is also checked using its receipt time.
If the process is killed, raw traces may still need recovery.

## Shared XLA driver and patches

This experiment and [Crosscuts](../../crosscuts/README.md) build the same
`seeded_contest` executable. [The driver](contest_driver_600.cc) reads contest
JSON, passes a timeout of up to 600 seconds to XLA and prints the final result.
Crosscuts selects `native`. The comparison here runs both encodings.

[prepare.sh](prepare.sh) exports the pinned XLA revision into a fresh build
directory and adds a separate `seeded_solver` target. It leaves the source
checkout untouched. The two OR-Tools patches apply to the C++ dependency
that Bazel builds for XLA (v9.11). The Python OR-Tools package is unaffected.

* [native.patch](native.patch) sets eight workers and the requested
  `IOPDDL_SEED`, records the start of `Solve` and exports the variable
  indices for each node's strategies. `IOPDDL_ENCODING=native` keeps XLA's
  memory reducer. Only `segment` selects the alternative memory constraints.
* [ortools-text-format.patch](ortools-text-format.patch) serializes solver
  parameters with protobuf `TextFormat` so OR-Tools can parse them again.
  Debug strings can include a prefix such as `goo.gle/debugstr`. The
  protobuf-lite path still uses binary serialization.
* [sat-observer.patch](sat-observer.patch) registers a CP-SAT solution
  callback. It uses the selector map in `IOPDDL_TRACE_MAP` to reconstruct
  each strategy vector and writes it to `IOPDDL_TRACE_OUT` with elapsed
  time since `IOPDDL_TRACE_ORIGIN`. The runners check memory limits in bytes
  and recompute integer costs for each vector. This gives the time to the
  first feasible plan and the best cost at each deadline, which the final
  response alone cannot provide.

[build.sh](build.sh) checks the prepared inputs, runs Bazel, verifies the
patched SAT interface and installs `bin/seeded_contest` in the calling
experiment directory. [build.slurm](build.slurm) supplies the cluster
resource limits. Crosscuts calls the same scripts directly with a separate
build directory. Both builds record their checksums in `build.sha256`.

## Reproduction

Use Linux with Slurm, Python 3.10+, GNU time and timeout, zstd, patch, flock, CMake, GCC 12,
Bazel 7.7.0, and a working OpenXLA build environment. Build the [LENS
validator](../competitors/README.md) with the competitor scripts first.
Obtain a checkout of [OpenXLA](https://github.com/openxla/xla) and the
[nlohmann 3.11.3 single header](https://github.com/nlohmann/json/blob/v3.11.3/single_include/nlohmann/json.hpp).
The preparation script exports the pinned OpenXLA revision and checks input
source hashes. Use a fresh build directory. The Draco campaign reused the
existing Bazel dependency cache.

Run from this directory. The partition and node constraint are set to the
Draco values in the Slurm scripts.

```bash
export PYTHON=$(command -v python3)
export BENCHMARKS=/absolute/path/to/benchmarks
manifest=$PWD/benchmarks.sha256
(cd "$BENCHMARKS" && sha256sum -c "$manifest")
"$PYTHON" -B -m unittest -v test_design
bash prepare.sh /path/to/xla /path/to/json.hpp /path/to/bazel
sbatch --wait -p standard -t 04:00:00 build.slurm
mkdir -p logs
smoke=$(sbatch --parsable --wait -J xla-check -t 00:05:00 -o check-%j.log run.slurm smoke)
bash submit.sh "${smoke%%;*}"
```

The smoke test checks both encodings against exhaustive enumeration and the
original evaluator. `submit.sh` queues the report to run after both arrays
finish, including when some tasks fail. Run logs, `trials.csv` and
`comparison.csv` go under `output/` by default. Set `IOPDDL_XLA_OUT` to an
absolute path for another campaign.

To regenerate the reports from the archived run JSON, run the following from
this directory with an empty output directory.

```bash
export IOPDDL_XLA_OUT=/absolute/path/to/archive-output
mkdir -p "$IOPDDL_XLA_OUT"
tar -xzf ../data/xla-native-logs.tar.gz -C "$IOPDDL_XLA_OUT"
tar -xzf ../data/xla-segment-logs.tar.gz -C "$IOPDDL_XLA_OUT"
"${PYTHON:-python3}" -B report.py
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

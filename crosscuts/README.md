# Crosscut experiments

[Tables S10 and S11](results/tables.md) · [Per-run scores](results/trials.csv) · [Bounds](results/bounds.csv) · [Convergence curves](results/convergence.pdf)

The pairs are C/M, D/N, E/O and I/R. The first letter is the contest graph
with Crosscuts. The second is the corresponding unrestricted graph.
This is a new ten-seed measurement of the rebuttal experiments. The original
XLA table used one seed. Both solvers run the oracle variant here.

### Findings from this run

* CP-SAT certifies both C/M optima and the E/O node-match optimum.
  With node and resharding matching, the proven increases are 0.54%
  for C/M and 0.57% for E/O. For D/N and I/R that variant still has no
  proven positive increase over the reference.
* XLA reached 5× in 33 of 40 full runs, 5 of 40 node-match runs,
  0 of 40 node-plus-resharding runs and 10 of 40 oracle runs.
  All ten oracle hits were on C/M.
* All 160 IOPDDL runs returned feasible solutions. Native XLA returned
  feasible plans in 140 of 160. All ten D/N and all ten I/R runs with
  node and resharding matching ended without a feasible assignment.
  These were solver misses under a 600-second backend limit. None of the
  320 convergence jobs ran out of memory.
* The 30 D/N, E/O and I/R XLA runs with node and resharding matching
  exceeded 32 GiB. The largest peak was 101.74 GiB. RAM allocated to
  the solver process is independent of the graph's original memory cap.

## Recompute the tables

From the repository root, run

```bash
uv sync --locked
uv run --locked crosscuts/report.py
# Optional figure
uv run --locked --extra plots crosscuts/plot.py
```

This uses only the checked-in events, bounds, original convergence results
and lower-bound inputs. No cluster or benchmark download is needed. The
[convergence file](results/convergence.jsonl.gz) has one JSON object per
trial with every reported candidate time and independently evaluated cost.
Rejected candidates have a null cost and a reason. The solver's final
response can repeat an earlier checkpoint. The full vectors and raw solver
output are retained under `crosscuts/work/runs/` when rerunning the study.
The published results include 12,707 candidate records, including final
responses. All passed both the integer Python evaluator and an independent
C++ check against the contest cost tables and memory limits.

### S10

For each pair the denominator is the original ten-seed median cost of
our unrestricted solver from Table S4, recovered from
[convergence.json](../convergence_and_ablation_experiment/convergence.json).
For a bound L and reference C the minimum increase is max(0, 100 × (L/C − 1)).
The feasible increase uses the least validated cost found for that variant.
The full-Crosscut column uses the [published full bounds](../lower_bounds/bounds.csv).

The eight reduced problems use the same [CP-SAT formulation](../lower_bounds/cp_sat.py)
as the lower-bound experiment, with edge marginals, an exact segment tree
in bytes, and a one-hour budget including model setup. The best feasible
IOPDDL plan from the ten trials on that exact variant provides the hint and
cutoff. The unrestricted bound also applies because each reduced graph
only adds constraints to the unrestricted problem. We report the stronger
of the two and retain both values in [costs.csv](results/costs.csv).
The lower-bound solver is separate from the cold-start XLA trials. Only
bounds recorded before 3,600 seconds count. Shutdown may take longer.
The full dual trace is in [bound_history.csv](results/bound_history.csv).

### S11

Targets are fixed across variants of a pair using the original best
unrestricted node-penalty plan. This is the same plan used to construct
the oracle groups. The exact denominators are in [costs.csv](results/costs.csv).
The time to a target is the first observed feasible plan at or below it.
A miss contributes infinity to the ten-seed median. At least six runs must
succeed for the median to be finite. The same rule is used for missing costs.
[medians.csv](results/medians.csv) includes the hit counts.

* Native OpenXLA uses its original memory reducer, eight workers and a
  600-second backend limit. It gets no starting solution. The S11 columns
  report median first feasible time, time to 5× and final cost ratio over
  the complete run. The two time columns include startup and construction.
  The per-seed and median CSVs additionally record best costs at 300 and
  600 seconds from process start (`wall_*`) and from the call to
  MPSolver::Solve (`solve_*`). The 300-second scores come from the same
  runs. The final response may arrive after the strict 600-second checkpoint.
* IOPDDL uses eight forks, node penalties and a 12-second initial inner
  timeout. Its total budget is 60 seconds for C/M, D/N and E/O, and 120
  seconds for I/R. We use its logged elapsed times, including preprocessing.
  The targets are 1.5×, 1.1× and 1.05×. Times on the text traces are rounded
  to hundredths of a second. The solution file also carries time to best.

The three modified variants are run for both solvers. Controls are full
Crosscuts for XLA and no Crosscuts for IOPDDL. Each of the 32 combinations
uses the same ten [seeds](prepare.py), for 320 trials. The controls were
rerun because the older IOPDDL binary differed and the normal XLA runs
stopped before the new 600-second limit.

## Graphs

[prepare.py](prepare.py) separates artificial equality edges from native
constraints, verifies the original tables, and restores pruned strategy
indices for N and R. It constructs every graph in the strategy space of
the first letter. The no-Crosscut graph keeps all native relations. Costs,
usages, lifetimes and capacity are unchanged. Each new subgroup is tied
by a star rooted at its lowest node index.

| Variant | Nodes tied within each original equality component |
|---|---|
| `full` | All original Crosscuts |
| `node` | Identical ordered node cost vectors |
| `both` | Node match and identical incident resharding cost profiles |
| `oracle` | Identical strategy index in the lifted unrestricted plan |
| `none` | No artificial equalities |

Incident tables are compared as multisets by direction and the peer's
original component. An edge contributes if it has a positive finite
resharding cost. A node with an ungrouped peer on such an edge stays
untied. Pure hard constraints remain in the graph. The generator verifies
that the full plan is feasible on every variant and that the unrestricted
plan survives the oracle grouping. The oracle plan is never supplied to
either convergence solver. Native XLA normalizes memory coefficients.
Its internal feasibility near a tight cap can differ from exact byte
feasibility, especially on I/R. All output plans are checked in bytes.

## Run fresh experiments

Use Linux x86-64, Python 3.12 or 3.13, Slurm, GNU time and timeout, curl,
unzip, patch, git and Bazel 7.7.0. Provide the original [benchmarks](../README.md).
The following commands run from the repository root.

```bash
uv sync --locked
uv run --locked crosscuts/test_crosscuts.py
git clone https://github.com/openxla/xla.git /path/to/xla
XLA_SOURCE=/path/to/xla bash crosscuts/setup.sh
uv run --locked crosscuts/submit.py --benchmarks ../benchmarks --dry-run
uv run --locked crosscuts/submit.py --benchmarks ../benchmarks
```

The setup script extracts the static CPU executable from the checksum-pinned
[jax-iopddl 0.1.0rc8 wheel](https://github.com/ti2-group/jax-iopddl/releases/tag/v0.1.0-rc.8).
It does not install JAX or require a GPU. It builds the seeded contest
driver from [OpenXLA 1975d22](https://github.com/openxla/xla/commit/1975d22b488a0c4c68f4c65463a5f12591d79505)
with the convergence experiment's OR-Tools observer and parameter serialization
patch. Build this on a suitable build host. Set `SEEDED_CONTEST` to an
absolute path to reuse the original executable instead. For a fresh build
whose binary hash differs due to compiler or host differences, verify the
build and set `ALLOW_REBUILD=1` when submitting. Each trial records the binary
and model digests.

The checkout, environment and generated files must be shared across nodes.
The published trials ran on Draco Intel Xeon Platinum 8360Y CPUs. Each
convergence trial is pinned to eight physical cores. We request 32 GiB for
IOPDDL and 64 GiB for XLA, with full node memory for XLA on `both`.
The separate CP-SAT bound jobs get full node memory and 24 workers
except for I/R node + resharding, which uses eight. Its initial 24-worker
attempt exhausted RAM after 55m13s and its partial bound is excluded.
The measured peak RSS and the 32 GiB threshold flag are in the trial CSV.
Peak RSS from GNU time is a process high-water mark and can undercount
aggregate memory across forks.

Fresh inputs, raw logs, checkpoint vectors and tables go to
`crosscuts/work/`, separate from the released results. Use a fresh work
directory for each study. The final Slurm job collects the new results.
To repeat this step after all tasks succeed, run

```bash
uv run --locked crosscuts/report.py --collect --results crosscuts/work/results
```

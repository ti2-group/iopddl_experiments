# Crosscut experiments

[Tables S10 and S11](results/tables.md) · [Per-run scores](results/trials.csv) · [Bounds](results/bounds.csv) · [Convergence curves](results/convergence.pdf)

The pairs are C/M, D/N, E/O and I/R. The first letter is the contest graph
with Crosscuts. The second is the corresponding unrestricted graph.
This is a new ten-seed measurement of the rebuttal experiments. The original
XLA table used one seed. Both solvers run the oracle variant here.

### Findings from this run

* Node matching raises cost by at least 38.70% for D/N and 31.63% for I/R
  relative to the historical unrestricted median. The best feasible plans
  cost 38.79% and 33.23% more, respectively.
* With node and resharding matching, the D/N and I/R plans beat that median
  by 0.41% and 1.14%. The median summarizes heuristic runs. The same plans
  are feasible on the unrestricted graphs at the same costs.
* CP-SAT certifies both C/M optima and the E/O node-match optimum. With
  node and resharding matching, the proven increases are 0.54% for C/M
  and 0.57% for E/O.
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
Each reduced cell reports two statistics. The proven increase is
`max(0, 100 × (L/C − 1))` for lower bound L and reference C. The change in
feasible cost is `100 × (U/C − 1)` for the cheapest validated plan U. The
first statistic has a zero floor. The second can be negative. The full
column uses the [published full bounds](../lower_bounds/bounds.csv).

The [bound jobs](lower.py) have a one-hour limit including model setup.
Each reduced graph only adds constraints to its unrestricted counterpart,
so we use the larger of the job's bound and the unrestricted bound.
[costs.csv](results/costs.csv) lists these separately, along with the
saved plan cost and the final values. [bounds.csv](results/bounds.csv)
records solver, runtime to best bound, total runtime and peak RSS.
[bound_history.csv](results/bound_history.csv) contains the dual updates.

* **D/N and I/R node match** use one Toulbar2 worker with root VAC and the
  two fixed memory multipliers per pair in [pricing.py](pricing.py).
  The seed comes from the N or R entry in [config.json](../lower_bounds/config.json).
  We price the original nodes before merging tied strategies. Each price
  is an integer divided by 2^48 and applies to one interval between sorted
  distinct lifetime endpoints. We round each node's total penalty down,
  then subtract the floor of capacity times the sum of prices from each
  inner lower bound. The saved node plan supplies the cutoff.
  `RELAXATION_SOLVED` means the fixed-price problem was solved exactly.
  The `closed` column refers to the original memory-constrained problem.
* **The other six jobs** use the [CP-SAT formulation](../lower_bounds/cp_sat.py)
  with edge marginals and a segment tree in bytes. The best feasible
  IOPDDL plan from the ten trials on that variant provides the hint and cutoff.

[plans.json.gz](results/plans.json.gz) contains four feasible assignments
from the Lagrangian search, keyed by pair and variant. Each entry contains
the original integer cost and one strategy per node. These plans are
additional candidates for S10 only. They never enter the cold-start trials
or the S11 targets. [prepare.py](prepare.py) checks their costs, edges
and memory caps on both the generated variants and the original N/R
benchmarks after mapping the strategy indices back.

To check all four plans and replay both Toulbar2 bounds without Slurm,
XLA or a new ten-seed run, use a fresh work directory and the original
[benchmarks](../README.md). Run from the repository root with CPython
3.12 and the [combined CPU environment](../README.md#requirements).

```bash
.venv-cpu/bin/python crosscuts/prepare.py ../benchmarks DN IR
.venv-cpu/bin/python crosscuts/lower.py 1  # D/N node
.venv-cpu/bin/python crosscuts/lower.py 3  # I/R node
```

The expected lower bounds are 279,622,236,558 and 487,918,754,266.
The commands write to `crosscuts/work/bounds/` and refuse to overwrite a run.
The saved multipliers and plans let you reproduce the results without
repeating the search that selected them.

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

The checked-in measurements used OR-Tools 9.11. The
[original reproduction scripts](https://github.com/ti2-group/iopddl_experiments/tree/ccec8a9d6515da74f0ebde2c7079faa7d7d6e589/crosscuts)
remain available. New XLA trials require the OR-Tools 9.12 contest runner
from the same `jax-iopddl` wheel as the [A–Y comparison](../convergence_and_ablation_experiment/xla/README.md).
The runner logs the start of the model export to CP-SAT for the solve clock.
The request-based JAX solver used by Gemma stays separate.

Use Linux x86-64, CPython 3.12, uv, Slurm, zstd, GNU time and timeout.
From a fresh checkout, use the original [benchmarks](../README.md) and
run from the repository root. Setup checks the shared CPU environment or
installs the [locked release](https://github.com/ti2-group/jax-iopddl/releases/tag/v0.1.0-rc.11)
if needed. See [the solver source](https://github.com/ti2-group/jax-iopddl/tree/v0.1.0-rc.11)
for the driver and bounds extension.

```bash
bash crosscuts/setup.sh
.venv-cpu/bin/python crosscuts/test_crosscuts.py
.venv-cpu/bin/python crosscuts/submit.py --benchmarks ../benchmarks --xla-only --dry-run
.venv-cpu/bin/python crosscuts/submit.py --benchmarks ../benchmarks --xla-only
```

The `--xla-only` mode runs 160 XLA trials. It verifies all generated
graph hashes and reuses the 160 archived IOPDDL trials and eight bound
jobs. The combined report goes to `crosscuts/work/results/`. Rebuild it
with `.venv-cpu/bin/python crosscuts/report.py --xla-only --results crosscuts/work/results`.
To run both solvers and recompute the bounds, omit `--xla-only` when
submitting and use a separate fresh checkout.

The checkout, environment and generated files must be shared across nodes.
The published trials ran on Draco Intel Xeon Platinum 8360Y CPUs. Each
convergence trial is pinned to eight physical cores. We request 32 GiB for
IOPDDL and 64 GiB for XLA, with full node memory for XLA on `both`.
The two Toulbar2 jobs request one core and 8 GiB each.
The six CP-SAT bound jobs get full node memory and 24 workers
except for I/R node + resharding, which uses eight. Its initial 24-worker
attempt exhausted RAM after 55m13s and its partial bound is excluded.
The measured peak RSS and the 32 GiB threshold flag are in the trial CSV.
Peak RSS from GNU time is a process high-water mark and can undercount
aggregate memory across forks.

Fresh inputs, raw logs, checkpoint vectors and tables go to
`crosscuts/work/`, separate from the released results. Use a fresh work
directory for each study. The final Slurm job collects the new results.
For a full two-solver run, repeat this step after all tasks succeed with

```bash
.venv-cpu/bin/python crosscuts/report.py --collect --results crosscuts/work/results
```

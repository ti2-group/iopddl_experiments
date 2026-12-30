# Adaptive node penalties and Lagrangian bundle baseline

This experiment reproduces the comparison reported in the paper between the
adaptive node-penalty solver (`node`) and a conventional time-indexed
Lagrangian relaxation optimized by a proximal bundle method (`bundle`).  The
bundle master keeps at most 24 cutting planes and approximately solves its
simplex dual using 48 Frank--Wolfe iterations with line search. Neither method
uses exact repair or an augmented-Lagrangian post-processing pass.

The matrix contains all 25 contest instances and the ten paper seeds, for 500
runs in total. All instances start with a 12 CPU-second Toulbar2 slice
and use the total budgets in `instances.tsv`. W has a 300-second total limit.
Runs use standard shared-node
Slurm allocations with the contest limits of 8 CPUs and 32 GiB RAM. Up to 48 runs
are executed concurrently; the array throttle may be lowered if required by the
cluster configuration.

## Published W measurements

[W_trials.csv](results/W_trials.csv) lists the ten paired seeds from the
Draco `w_published_timeout_comparison` study. Each method used eight CPUs
and the same published binary (SHA-256
`a86571231aa4d0998d57fff6c708092578af911144c31a73c3b34c2079bf0bab`).
The [node](raw/node/W/) and [bundle](raw/bundle/W/) logs include the
initial budget, seed, cost records and worker traces. Only machine-specific
paths and trailing whitespace have been removed. GNU time output accompanies
each log. The watchdog's kill grace is separate from the solver budget.

Run `python3 summarize.py` to refresh W from these 20 logs and their
exit statuses. The other 480 rows retain the original published measurements.
The W medians are 12,531,161,800,000 (node) and 14,081,067,200,000 (bundle).
The median of the ten paired bundle/node ratios is 1.12184.
The separate node/global ablation needs full strategy vectors and uses
its own logs in [the convergence study](../convergence_and_ablation_experiment/README.md).

## Reproduce the paired comparison

The paper uses the [500 paired trials](results/exclusive/) for both methods.
[collect_draco.py](collect_draco.py) extracts the final costs, improving incumbents
and per-round values from the study logs. With no arguments it refreshes
the W records from the included logs, keeping the other 480 exclusive-node
trials. The separate shared-node summaries in `results/` use the same W pairs.

Run from the repository root after [CPU setup](../README.md#requirements).
With eight dedicated cores and 32 GiB of RAM, allow six minutes for K.

~~~bash
.venv-cpu/bin/python lagrange_baseline_experiment/trials.py K --seed 1
~~~

Each invocation checks the installed executables, runs both methods and
validates each solution against the original graph. Logs and plans go to
`new-trials/`. Use a new `--output` directory for repeats. To repeat all
500 runs with the common 12-second inner slice, allow 25 serial hours.

~~~bash
for i in {A..Y}; do
  for seed in $(cat lagrange_baseline_experiment/seeds.txt); do
    .venv-cpu/bin/python lagrange_baseline_experiment/trials.py "$i" --seed "$seed" --output rerun
  done
done
~~~

## Run on Slurm

Install the [combined CPU wheel](../README.md#requirements) at the
repository root. Place the uncompressed JSON benchmark directory next
to the repository or set `IOPDDL_BENCHMARK_DIR` to an absolute path.
Run from this directory with Slurm, GNU timeout and GNU time.

```bash
bash submit.sh
```

Both methods run the same installed executable. The submitter records
its checksum and checks it on every task. Fresh outputs are under `work/`.
To repeat collection run `python3 summarize.py --work`. Fresh runs use the
[rc11 solver source](https://github.com/ti2-group/jax-iopddl/blob/v0.1.0-rc.11/main.cpp).

The evaluation and dependent summary job IDs are printed by `submit.sh`. Raw
logs are stored below `work/raw/`; compact reproducibility data is written to
`work/results/`:

- `per_run.csv`: final feasible cost and time for every method/instance/seed;
- `per_instance.csv`: aggregate final-cost statistics;
- `bundle_vs_node.csv`: paired method comparison;

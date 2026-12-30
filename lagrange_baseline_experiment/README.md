# Adaptive node penalties and Lagrangian bundle baseline

This experiment reproduces the comparison reported in the paper between the
adaptive node-penalty solver (`node`) and a conventional time-indexed
Lagrangian relaxation optimized by a proximal bundle method (`bundle`).  The
bundle master keeps at most 24 cutting planes and approximately solves its
simplex dual using 48 Frank--Wolfe iterations with line search. Neither method
uses exact repair or an augmented-Lagrangian post-processing pass.

The matrix contains all 25 contest instances and the ten paper seeds, for 500
runs in total. All instances start with a 12 CPU-second Toulbar2 slice
and use the total budgets in [`instances.tsv`](instances.tsv). W has a 300-second total limit.
Fresh runs use standard shared-node
Slurm allocations with the contest limits of 8 CPUs and 32 GiB RAM. Up to 48 runs
are executed concurrently; the array throttle may be lowered if required by the
cluster configuration.

## Recorded measurements

The two September 10, 2026 Draco runs used the same executable, seeds, CPU
and memory limits. The first reserved whole nodes and the second allowed
other jobs on the nodes. With a fixed time budget the two runs can finish
different numbers of iterations.

- [paper_runs.csv](results/paper_runs.csv) contains the trials used in the paper.
  The 480 non-W rows come from the dedicated-node run (Slurm array 8911085).
  [incumbents.csv](results/incumbents.csv) records each improvement in feasible
  cost within the budget. [rounds.csv](results/rounds.csv) gives the best valid
  incumbent and latest worker time per node-penalty round for Figure 8.
- [per_run.csv](results/per_run.csv) contains the shared-node replication
  (array 8912143 for the 480 non-W rows). Run [`python3 summarize.py`](summarize.py)
  to verify its [instance summaries](results/per_instance.csv) and
  [paired ratios](results/bundle_vs_node.csv).

Both tables use the same 20 updated W trials on shared nodes, with a 12-second
initial inner limit and 300 seconds overall. The [node/global ablation](../convergence_and_ablation_experiment/README.md)
uses separate runs with full assignments and greedy pass timings.

## Reproduce the paired comparison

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
To repeat collection run [`python3 summarize.py --work`](summarize.py). Fresh runs use the
[rc11 solver source](https://github.com/ti2-group/jax-iopddl/blob/v0.1.0-rc.11/main.cpp).

The evaluation and dependent summary job IDs are printed by [`submit.sh`](submit.sh). Raw
logs are stored below `work/raw/`; compact reproducibility data is written to
`work/results/`:

- `per_run.csv`: final feasible cost and time for every method/instance/seed;
- `per_instance.csv`: aggregate final-cost statistics;
- `bundle_vs_node.csv`: paired method comparison;
- `incumbents.csv` and `rounds.csv`: improvement and convergence traces.

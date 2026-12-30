# Adaptive node penalties and Lagrangian bundle baseline

This experiment reproduces the comparison reported in the paper between the
adaptive node-penalty solver (`node`) and a conventional time-indexed
Lagrangian relaxation optimized by a proximal bundle method (`bundle`).  The
bundle master keeps at most 24 cutting planes and approximately solves its
simplex dual using 48 Frank--Wolfe iterations with line search. Neither method
uses exact repair or an augmented-Lagrangian post-processing pass.

The matrix contains all 25 contest instances and the ten paper seeds, for 500
runs in total. New runs start with a 12 CPU-second Toulbar2 slice on all
instances and use the total budgets in `instances.tsv`. The archived paper
results used an initial slice of 30 seconds for W. Runs use standard shared-node
Slurm allocations with the contest limits of 8 CPUs and 32 GiB RAM. Up to 48 runs
are executed concurrently; the array throttle may be lowered if required by the
cluster configuration.

## Reproduce the paired comparison

The paper uses the [500 dedicated-node trials](results/exclusive/) for both methods.
[collect_draco.py](collect_draco.py) extracts the final costs, improving incumbents
and per-round values from the original study logs. The shared-node runs in
`results/` are separate.

Run from the repository root after [CPU setup](../README.md#requirements).
With eight dedicated cores and 32 GiB of RAM, allow six minutes for K.

~~~bash
.venv-cpu/bin/python lagrange_baseline_experiment/trials.py K --seed 1
~~~

Each invocation checks the installed executables, runs both methods and
validates each solution against the original graph. Logs and plans go to
`new-trials/`. Use a new `--output` directory for repeats. To repeat all
500 runs with the paper's 30-second inner slice for W, allow 25 serial hours.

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
To repeat collection run `python3 summarize.py --work`. The archived CSVs record the original comparison. Fresh runs use the
[rc10 solver source](https://github.com/ti2-group/jax-iopddl/blob/v0.1.0-rc.10/main.cpp).

The evaluation and dependent summary job IDs are printed by `submit.sh`. Raw
logs are stored below `work/raw/`; compact reproducibility data is written to
`work/results/`:

- `per_run.csv`: final feasible cost and time for every method/instance/seed;
- `per_instance.csv`: aggregate final-cost statistics;
- `bundle_vs_node.csv`: paired method comparison;

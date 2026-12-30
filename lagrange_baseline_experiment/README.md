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

## Published measurements

[Per-run costs](results/per_run.csv), [instance summaries](results/per_instance.csv)
and [paired ratios](results/bundle_vs_node.csv) cover the full matrix.
Run `python3 summarize.py` from this directory to verify both summary
tables against the 500 per-run records. The log column records paths
relative to the original study directory. Fresh runs use the same layout
under `work/`.

The W rows use the ten matched 12-second seed pairs from Draco, with the
same binary as the rest of the comparison. The [node/global ablation](../convergence_and_ablation_experiment/README.md)
records separate measurements with full assignments and greedy pass timings.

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

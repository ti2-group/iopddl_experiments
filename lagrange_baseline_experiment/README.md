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
results used an initial slice of 30 seconds for W. See the [paired W rerun](../draco/w_timeout/README.md) for the comparison. Runs use standard shared-node Slurm
allocations with the contest limits of 8 CPUs and 32 GiB RAM. Up to 48 runs are
executed concurrently; the array throttle may be lowered if required by the
cluster configuration.

## Run on Slurm

Place the benchmark directory next to the repository (the default expected by
the other supplement experiments), then run from this directory:

```bash
bash submit.sh
```

Set `IOPDDL_BENCHMARK_DIR` to use another benchmark location. On Draco the
submission script extracts the exact published Linux solver executable from
`../solver/bin/iopddl.zip` and verifies its SHA-256 checksum before submitting
the jobs. Slurm, `unzip`, GNU `timeout`, and GNU `time` are required. See the
solver README if you prefer to compile the executable from source.

The evaluation and dependent summary job IDs are printed by `submit.sh`. Raw
logs are stored below `raw/`; compact reproducibility data is written to
`results/`:

- `per_run.csv`: final feasible cost and time for every method/instance/seed;
- `per_instance.csv`: aggregate final-cost statistics;
- `bundle_vs_node.csv`: paired method comparison;

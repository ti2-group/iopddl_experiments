# Running competitor submissions on a CPU cluster

The main matrix has 1,000 trials across A–Y using the four public submissions
on the [contest leaderboard](https://github.com/asplos-contest/2025/blob/main/IOPDDL.md).
The [per-run CSV](../data/competitor_trials.csv) also includes 120 Morozov trials
with 1.5× budgets and 50 trials with the local-move cutoff patch on N, R, T, U
and X. Filter `phase=full` for the main matrix.

| Solver | Source revision | Seed handling |
| --- | --- | --- |
| Morozov | [6258e2c](https://github.com/scanhex/iopddl/tree/6258e2c399a8cc4734d643caf7a71cccb1c68ea1) | Explicit seed |
| Spengler and Grahn (`uppsala`) | [0ac198c](https://github.com/StephanSpengler/iopddl-submission/tree/0ac198c9530c739104b6e6528044f37e0f3ff94b) | Native initialization, seed column identifies the repetition |
| Aoyama | [72fd337](https://github.com/kotamanegi/iopddl-solution/tree/72fd33715470626315e94c7840eb796cafa5daa5) | Explicit seed with thread-local RNG |
| LENS | [5642501](https://github.com/thustorage/iopddl/tree/56425012754bdccfef9009d4b82f6d9b9a598cb6) | Native initialization, seed column identifies the repetition |

Trials use eight physical cores on exclusive Slurm nodes, a 32 GiB
Slurm request, and the original 60–300 second budget ladder. The instrumentation
captures strategy vectors for an independent original-cost and memory check.
It also pins the Spengler and Grahn build to eight workers and serializes
shared incumbent updates. Aoyama retains six solver workers. Build
compatibility changes are in `instrument.py`.

## Reproduce

Use Linux with Git, GCC 12, CMake 3.26+, Python 3.10+, zstd and Slurm. From this
directory, run the following. Build on a machine with the requested compilers
and memory available.

```bash
export IOPDDL_BENCHMARK_DIR=/absolute/path/to/benchmarks
export PYTHON=$(command -v python3)
bash prepare.sh
bash build.sh
bash submit.sh
```

The additional Morozov runs are available with `bash submit.sh morozov_extra`
and `bash submit.sh morozov_no_cutoff`. For one short smoke test on an allocated
node with eight physical cores, run `"$PYTHON" run.py 0 smoke`. Set
`IOPDDL_COMPETITOR_OUT` to choose another output directory. Run
`"$PYTHON" summarize.py` after completion to generate the per-run CSV. The
Slurm array groups the 25 instances for one solver and repetition into an
allocation. Each trial retains its own budget.

## Read the data

`first_valid_s` and `best_cost_at_budget` use validated observations within
the process-clock budget. `returned_cost` is the separately validated final
vector, which can arrive after the deadline. Blank cost fields indicate that
no eligible validated observation was available. The run JSON includes the
full validated incumbent history and the process return status.

The [log archives](../README.md) contain the original stdout, stderr and
per-run validation JSON. The intermediate strategy-vector dumps from this
matrix and the two Morozov follow-ups occupy about 121 GiB compressed.
A reproduction writes those dumps as `*.trace.gz` alongside the solver logs.

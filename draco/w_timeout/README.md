# Instance W inner-timeout comparison

The published executable ran W for 300 seconds with 8 CPUs and a 32 GiB
Slurm request. Both node penalties and bundle ran at 12 and 30 initial CPU
seconds for each of the ten paper seeds. Each pair shares one allocation and
the order alternates by seed.

All 40 runs reported a valid incumbent. The median paired final-cost change
from 30 to 12 seconds rounds to 0.000% for both methods. This supports using
the default 12-second slice in new baseline runs on W.

[Per-seed CSV](../data/w_timeout_pairs.csv) · [Summary](../data/w_timeout_summary.txt) · [Full logs](../data/w-timeout-logs.tar.gz)

To reproduce, run `bash submit.sh` from this directory with Slurm, zstd and
unzip available. Set `IOPDDL_BENCHMARK_DIR` to the input directory, or set
`IOPDDL_W_BENCHMARK` to the absolute path of an already decompressed W input.
New logs and summaries go under `output/`. Set `IOPDDL_W_OUT` to an
absolute path for another campaign. The summary job reads the first and best
valid incumbent printed by each solver and writes `paired_results.csv` and
`summary.txt`.

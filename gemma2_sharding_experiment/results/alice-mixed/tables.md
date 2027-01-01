| GPUs | Workload | IOPDDL objective | IOPDDL GPU | CP-SAT objective | CP-SAT GPU |
|---:|---|---:|---:|---:|---:|
| 4 | SFT | 1.452 | 1.511 | 1.452 | 1.510 |
| 4 | 512 tokens | 3.539 | 3.324 | 3.539 | 3.316 |
| 4 | 2,048 tokens | 5.558 | 5.380 | 5.558 | 5.379 |
| 8 | SFT | 1.033 | 1.004 | 1.870 | 2.372 |
| 8 | 512 tokens | 2.300 | 2.216 | 2.300 | 2.303 |
| 8 | 2,048 tokens | 3.696 | 3.656 | 3.696 | — |
| 8 | 8,160 tokens | 9.522 | 8.696 | 9.522 | 8.704 |

## Eight-GPU SFT by search budget

Medians include only seeds with a measured step at that cutoff. Error is the median absolute percentage error relative to each measurement. Each solver used three seeds.

| Solver | Minutes | Prior objective | Prior GPU | Prior error | Timed | New objective | New GPU | New error | Timed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| IOPDDL | 5 | 1.033 | 1.003 | 3.0% | 3 | 1.033 | 1.004 | 2.9% | 3 |
| CP-SAT | 5 | — | — | — | 0 | 4.798 | 6.333 | 23.9% | 2 |
| CP-SAT | 10 | — | — | — | 0 | 3.352 | 4.277 | 21.4% | 2 |
| CP-SAT | 15 | — | — | — | 0 | 2.240 | 3.022 | 25.9% | 2 |
| CP-SAT | 30 | — | — | — | 0 | 1.982 | 2.641 | 25.0% | 2 |
| CP-SAT | 60 | — | — | — | 0 | 1.870 | 2.372 | 21.2% | 1 |

## Token agreement by distinct layout

Each replay generates exactly 32 greedy tokens. A match requires the same token at the same position as the A6000 reference.

| GPUs | Prompt | Solver | All 32 match | Layouts | Matching positions |
|---:|---|---|---:|---:|---:|
| 4 | 2,048 tokens | CP-SAT | 3 | 3 | 32 |
| 4 | 2,048 tokens | IOPDDL | 1 | 1 | 32 |
| 4 | 512 tokens | CP-SAT | 3 | 3 | 32 |
| 4 | 512 tokens | IOPDDL | 1 | 1 | 32 |
| 8 | 8,160 tokens | CP-SAT | 1 | 11 | 23–32 |
| 8 | 8,160 tokens | IOPDDL | 1 | 3 | 26–32 |
| 8 | 2,048 tokens | CP-SAT | 10 | 10 | 32 |
| 8 | 2,048 tokens | IOPDDL | 0 | 2 | 25 |
| 8 | 512 tokens | CP-SAT | 8 | 10 | 21–32 |
| 8 | 512 tokens | IOPDDL | 2 | 2 | 32 |

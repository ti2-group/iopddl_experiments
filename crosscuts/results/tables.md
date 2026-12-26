# Crosscut results

[Methods and reproduction](../README.md) · [Convergence curves](convergence.pdf) · [Exact costs](costs.csv) · [Per-seed results](trials.csv)

S10 uses the original unrestricted median cost. Each reduced cell shows the proven increase (floored at zero) / change in the best feasible cost. Negative changes mean the plan beats the historical median. These two statistics are not interval endpoints.

## S10 · Cost increase

| Pair | Full | Node match | Node + resharding |
| --- | ---: | ---: | ---: |
| C/M | 68.4% | 26.37% / 26.37% | 0.54% / 0.54% |
| D/N | 53.4% | 38.70% / 38.79% | 0.00% / -0.41% |
| E/O | 48.9% | 25.42% / 25.42% | 0.57% / 4.07% |
| I/R | 57.4% | 31.63% / 33.23% | 0.00% / -1.14% |

S11 uses the best archived unrestricted plan per pair. All entries use ten seeds. Misses count as infinite before taking medians. A dash means no finite median.

## S11 · Native XLA, first plan (s) / 5× target (s) / final cost ratio

| Pair | Full | Node match | Node + resharding | Oracle |
| --- | ---: | ---: | ---: | ---: |
| C/M | 25.30 / 97.71 / 2.28× | 54.31 / — / 11.57× | 112.32 / — / 79.04× | 30.46 / 246.14 / 2.53× |
| D/N | 25.31 / 364.53 / 3.33× | 84.35 / — / 13.08× | — / — / — | 42.58 / — / 10.86× |
| E/O | 27.95 / 113.20 / 2.14× | 53.14 / — / 7.55× | 132.59 / — / 21.16× | 66.84 / — / 18.07× |
| I/R | 33.35 / 530.75 / 4.60× | 120.25 / — / 16.40× | — / — / — | 73.25 / — / 18.43× |

## XLA · Seeds with a feasible plan / seeds reaching 5× (out of ten)

| Pair | Full | Node match | Node + resharding | Oracle |
| --- | ---: | ---: | ---: | ---: |
| C/M | 10 / 10 | 10 / 2 | 10 / 0 | 10 / 10 |
| D/N | 10 / 6 | 10 / 2 | 0 / 0 | 10 / 0 |
| E/O | 10 / 10 | 10 / 0 | 10 / 0 | 10 / 0 |
| I/R | 10 / 7 | 10 / 1 | 0 / 0 | 10 / 0 |

## XLA · Cost ratio after 300 / 600 seconds including startup

| Pair | Full | Node match | Node + resharding | Oracle |
| --- | ---: | ---: | ---: | ---: |
| C/M | 2.54× / 2.28× | 25.67× / 11.57× | 124.55× / 79.04× | 3.08× / 2.53× |
| D/N | 4.95× / 3.33× | 16.27× / 13.08× | — / — | 18.86× / 10.86× |
| E/O | 2.73× / 2.14× | 19.89× / 7.55× | 22.49× / 21.16× | 24.93× / 18.07× |
| I/R | 8.12× / 4.60× | 19.94× / 16.40× | — / — | 23.18× / 18.43× |

## S11 · IOPDDL, times to 1.5× / 1.1× / 1.05× (s)

| Pair | Node match | Node + resharding | Oracle | No Crosscuts |
| --- | ---: | ---: | ---: | ---: |
| C/M | 2.81 / — / — | 2.69 / 2.89 / 3.01 | 2.74 / 2.74 / 2.74 | 1.71 / 1.72 / 2.15 |
| D/N | 4.42 / — / — | 4.39 / 18.34 / 42.73 | 3.93 / 8.62 / 9.63 | 2.32 / 4.69 / 27.73 |
| E/O | 7.68 / — / — | 9.37 / 10.97 / — | 7.56 / 9.84 / 21.12 | 4.70 / 18.56 / 19.85 |
| I/R | 7.91 / — / — | 15.21 / 84.81 / — | 9.79 / 18.38 / 19.34 | 14.59 / 51.97 / 76.66 |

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
| C/M | 26.02 / 98.90 / 2.28× | 54.46 / 371.80 / 3.61× | 117.79 / — / 42.67× | 30.16 / 128.37 / 2.27× |
| D/N | 24.92 / 304.36 / 2.63× | 87.44 / — / 8.00× | — / — / — | 45.64 / 388.50 / 3.26× |
| E/O | 27.90 / 81.62 / 1.94× | 48.50 / 508.15 / 2.76× | 137.94 / — / 22.96× | 60.89 / — / 7.45× |
| I/R | 34.80 / 245.11 / 2.73× | 124.61 / — / 15.63× | — / — / — | 60.02 / — / 8.00× |

## XLA · Seeds with a feasible plan / seeds reaching 5× (out of ten)

| Pair | Full | Node match | Node + resharding | Oracle |
| --- | ---: | ---: | ---: | ---: |
| C/M | 10 / 10 | 10 / 7 | 10 / 0 | 10 / 10 |
| D/N | 10 / 8 | 10 / 1 | 0 / 0 | 10 / 9 |
| E/O | 10 / 10 | 10 / 8 | 10 / 0 | 10 / 0 |
| I/R | 10 / 9 | 10 / 0 | 0 / 0 | 9 / 1 |

## XLA · Cost ratio after 300 / 600 seconds including startup

| Pair | Full | Node match | Node + resharding | Oracle |
| --- | ---: | ---: | ---: | ---: |
| C/M | 2.33× / 2.28× | 8.51× / 3.61× | 79.70× / 47.08× | 2.39× / 2.30× |
| D/N | 5.61× / 2.63× | 16.85× / 8.00× | — / — | 7.29× / 3.35× |
| E/O | 2.16× / 1.94× | 15.76× / 2.76× | 23.75× / 22.96× | 17.79× / 7.48× |
| I/R | 4.63× / 2.75× | 21.14× / 15.73× | — / — | 19.43× / 8.12× |

## S11 · IOPDDL, times to 1.5× / 1.1× / 1.05× (s)

| Pair | Node match | Node + resharding | Oracle | No Crosscuts |
| --- | ---: | ---: | ---: | ---: |
| C/M | 2.81 / — / — | 2.69 / 2.89 / 3.01 | 2.74 / 2.74 / 2.74 | 1.71 / 1.72 / 2.15 |
| D/N | 4.42 / — / — | 4.39 / 18.34 / 42.73 | 3.93 / 8.62 / 9.63 | 2.32 / 4.69 / 27.73 |
| E/O | 7.68 / — / — | 9.37 / 10.97 / — | 7.56 / 9.84 / 21.12 | 4.70 / 18.56 / 19.85 |
| I/R | 7.91 / — / — | 15.21 / 84.81 / — | 9.79 / 18.38 / 19.34 | 14.59 / 51.97 / 76.66 |

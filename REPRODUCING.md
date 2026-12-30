# Reproduce the paper

## Analyze the recorded trials

Run from the repository root with Python 3.12 and [uv](https://docs.astral.sh/uv/).
Google supplies the [25 IOPDDL instances](https://github.com/google/iopddl/tree/8a61c4359c5a330a04c8ef1780402cc254d28f29/benchmarks)
separately. The [download script](download-benchmarks.py) verifies and unpacks them in `../benchmarks/`
(about 4.7 GiB). Rerunning it reuses existing files.

~~~bash
uv sync --locked --extra plots --python 3.12
uv run --no-sync download-benchmarks.py
uv run --no-sync reproduce.py
for name in medians scores gaps; do
  diff "results/$name.csv" "paper-results/$name.csv"
done
~~~

Expect no differences. An infinite median means fewer than six eligible runs.
The analysis takes a few minutes on CPU without model weights, CUDA or Slurm.
Add `--tex` to [reproduce.py](reproduce.py) for the paper fonts with LaTeX, Libertine and newtxmath.
The generated tables, figures and LaTeX rows are in `paper-results/`.

| Paper result | Inputs and outputs | Check |
| --- | --- | --- |
| Fig. 1 | [draco-incumbents.csv](lagrange_baseline_experiment/results/exclusive/draco-incumbents.csv), [competitor_trials.csv](convergence_and_ablation_experiment/data/competitor_trials.csv) and [xla_trials.csv](convergence_and_ablation_experiment/data/xla_trials.csv) → comparison.pdf, [medians.csv](results/medians.csv), [scores.csv](results/scores.csv), comparison-rows.tex | Ours 19.94, corrected Morozov 15.27. Native XLA has 13 finite medians |
| Fig. 7 | [iopddl_final_results.csv](iopddl_final_results.csv) → printed totals. The paper retains the official chart | 18.74 vs 13.84. Exclude A, G, M, S, Y from totals |
| Fig. 8 | [draco-rounds.csv](lagrange_baseline_experiment/results/exclusive/draco-rounds.csv) and [draco-incumbents.csv](lagrange_baseline_experiment/results/exclusive/draco-incumbents.csv) → convergence.csv and convergence_small/large.pdf | Both panels use six instances and ten seeds |
| Fig. 9 | [global_convergence.json](convergence_and_ablation_experiment/global_convergence.json) and [convergence.json](convergence_and_ablation_experiment/convergence.json) → global-ablation.csv | First and final global cost relative to the matched median node cost. Y ends at 2.29× |
| Fig. 10 | [draco-incumbents.csv](lagrange_baseline_experiment/results/exclusive/draco-incumbents.csv) and [draco-runs.csv](lagrange_baseline_experiment/results/exclusive/draco-runs.csv) → lagrange_vs_node.pdf | Median paired bundle/node ratio exceeds one on 16/22 SFT graphs, with a median ratio of 1.122 on W |
| Figs. 11 and 13 | [ablation.json](convergence_and_ablation_experiment/ablation.json) → greedy-ablation.csv | Per-pass times and percentage cost reductions |
| Fig. 12 | [lower_bounds/bounds.csv](lower_bounds/bounds.csv) and per-seed minima → [gaps.csv](results/gaps.csv), gaps.pdf, bounds-rows.tex | 1.69% median on 22 SFT graphs, 0.29% tied and 6.78% untied |
| Iterative mesh expansion | [gaps.csv](results/gaps.csv) → simplified lower bound divided by unrestricted median cost | P/F = 1.795 and Q/H = 0.99999 |
| Tables 2 and 3 | [crosscuts/results/costs.csv](crosscuts/results/costs.csv), [convergence.jsonl.gz](crosscuts/results/convergence.jsonl.gz) and the release node runs → crosscut-rows.tex, matching-rows.tex and targets.csv | Full minimum increases 48.7–68.4%, combined matching reaches 0/40 XLA targets |
| Table 4 | [gemma2_sharding_experiment/results/gemma.csv](gemma2_sharding_experiment/results/gemma.csv) → gemma-summary.csv and gpu-rows.tex | 320 solver trials, 265 measured checkpoints, 8 replay memory failures. No eight-device timing claim |

## Where the measurements come from

- [Paired solver runs](lagrange_baseline_experiment/results/exclusive/) cover both methods, 25 instances and ten seeds. All use a 12-second initial inner budget. The 480 non-W trials ran on dedicated Draco nodes. For W we use the 20 matched rows in [the shared run table](lagrange_baseline_experiment/results/exclusive/draco-runs.csv) from the same binary on shared Draco nodes. Each W trial used eight CPUs, 32 GiB and 300 seconds overall. The directory name `exclusive` is retained for compatibility. The convergence curves use rounds observed for all ten seeds and 95% bootstrap intervals (1,000 resamples, seed 1). The [Crosscut analysis](crosscuts/README.md) reports its original reference values. To obtain Tables 2 and 3, [`reproduce.py`](reproduce.py) recomputes ratios and time to target using the paired runs.
- [Contest and XLA trials](convergence_and_ablation_experiment/data/) include both native and segment-tree XLA. Use the corrected Morozov trials for N, R, T, U and X. Figures 9, 11 and 13 use separate convergence logs. We reran W with the published rc11 wheel to record full assignments and greedy passes. Other instances keep their earlier traces. Use [`reproduce.py --tex`](reproduce.py) to recreate the [ablation figures](convergence_and_ablation_experiment/original-plots/). The [K and S assignments](convergence_and_ablation_experiment/data/greedy-witnesses.json) are separate checks.
- [Gemma trials](gemma2_sharding_experiment/results/) include failed replays and missing plans. The additional two-device SFT searches have no matching replay measurements. Multiple cutoffs within a search are correlated.

Run [`python lagrange_baseline_experiment/summarize.py`](lagrange_baseline_experiment/summarize.py) to verify the
shared-node summaries against the published per-run table. The paper
analysis reads the paired run, incumbent and round CSVs directly.

## Run new experiments

Install the [CPU wheel](README.md#requirements) on Linux x86-64.
The following commands [test the wheel](test-wheel.py), solve B, [check its plan](lower_bounds/check_plan.py) and [compute an independent bound](lower_bounds/run.py). Expect cost and bound 532843. If the short bound run times out, remove `--seconds 60`.

~~~bash
bash setup-wheel.sh
source .venv-cpu/bin/activate
python test-wheel.py
python download-benchmarks.py
b=../benchmarks/asplos-2025-iopddl-B.json
iopddl "$b" 60 -j 8 -s 1 --solution-out B-plan.json
python lower_bounds/check_plan.py "$b" B-plan.json
python lower_bounds/run.py B --seconds 60
~~~

Use the same CPU environment for the [paired comparison](lagrange_baseline_experiment/trials.py), [Crosscut tests](crosscuts/test_crosscuts.py), [graph preparation](crosscuts/prepare.py) and [bound runs](crosscuts/lower.py).

~~~bash
python lagrange_baseline_experiment/trials.py K --seed 1
python crosscuts/test_crosscuts.py
python crosscuts/prepare.py ../benchmarks DN IR
python crosscuts/lower.py 1
python crosscuts/lower.py 3
~~~

Expect D/N and I/R node-match bounds of 279622236558 and 487918754266.
For larger runs see [paired trials](lagrange_baseline_experiment/README.md),
[competitors and ablations](convergence_and_ablation_experiment/README.md),
[native XLA](convergence_and_ablation_experiment/xla/README.md),
[lower bounds](README.md#lower-bounds), [Crosscuts](crosscuts/README.md)
and [Gemma preparation and replay](gemma2_sharding_experiment/README.md#prepare-the-checkpoint).

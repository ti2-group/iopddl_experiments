"""Recompute the ASPLOS evaluation from the pinned experiment checkout."""

import argparse
import gzip
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from lower_bounds.run import evaluate, read_problem

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import FuncFormatter

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", type=Path, default=Path("paper-results"))
parser.add_argument("--tex", action="store_true", help="use the paper's Libertine TeX fonts")
args = parser.parse_args()
root, out = Path(__file__).resolve().parent, args.out
out.mkdir(exist_ok=True, parents=True)
exp = root / "convergence_and_ablation_experiment"
data = exp / "data"
lag = root / "lagrange_baseline_experiment"
seeds = [int(x) for x in (lag / "seeds.txt").read_text().split()]
letters = list("ABCDEFGHIJKLMNOPQRSTUVWXY")
tied = list("ACDEFHIJLPQW")
free = list("KMNORSTUXY")
sft = sorted(tied + free)
hidden = sorted(set(letters) - set("AGMSY"))
budget = {i: 60 * (1 + j // 5) for j, i in enumerate(letters)}
bounds = pd.read_csv(root / "lower_bounds/bounds.csv", index_col="instance")
lb = bounds.lower_bound
assert list(lb.index) == letters and len(seeds) == 10


def matrix(rows, field, seed="seed"):
    m = rows.pivot(index="instance", columns=seed, values=field)
    assert m.shape == (25, 10) and len(rows) == 250
    return m.loc[letters, seeds]


# Match by seed. The W pairs come from the separate 12-second sweep.
study = lag / "results/exclusive"
records = pd.read_csv(study / "draco-incumbents.csv")
reference = pd.read_csv(study / "draco-runs.csv")
assert (
    len(reference) == 500
    and reference.has_valid_incumbent.all()
    and (reference.exit_code == 0).all()
)
assert records.time.between(0, records.instance.map(budget)).all()
assert (records.cost < 10**18).all()
w = pd.read_csv(lag / "results/W_trials.csv")
assert len(w) == 20 and w.initial_timeout.eq(12).all() and w.budget_s.eq(300).all()
for r in w.itertuples():
    row = reference.query('instance == "W" and config == @r.method and seed == @r.seed')
    assert len(row) == 1 and row.iloc[0].final_feasible_cost == r.final_cost


def best(method):
    events = records[records.config == method]
    results = matrix(events.groupby(["instance", "seed"], as_index=False).cost.min(), "cost")
    expected = matrix(reference[reference.config == method], "final_feasible_cost")
    assert results.notna().all().all() and (results == expected).all().all()
    return results


node_trace = records[records.config == "node"]
node = best("node")
med = node.median(axis=1)
assert (node.min(axis=1) >= lb * (1 - 5e-9)).all()
# Cost traces have nine significant digits. Preserve this precision for ratios.
gap = 100 * (node.div(lb, axis=0) - 1)
g = gap.median(axis=1)
for label, ids in [("all", letters), ("SFT", sft), ("tied SFT", tied), ("untied SFT", free)]:
    print(f"{label} n={len(ids)} median gap {g[ids].median():.4f}% max {g[ids].max():.4f}%")
print("Mesh expansion", lb.P / med.F, lb.Q / med.H)
official = pd.read_csv(root / "iopddl_final_results.csv", index_col=0).drop("XLA").astype(float)
scores = official[hidden].min().div(official[hidden]).sum(axis=1)
print("Official top six", scores.nlargest(6).round(2).tolist())

# Replace just the five affected Morozov cells with the paired cutoff fix.
c = pd.read_csv(data / "competitor_trials.csv")
x = pd.read_csv(data / "xla_trials.csv")
costs = {"Ours": node}
for method, rows in c[c.phase == "full"].groupby("method"):
    m = matrix(rows, "best_cost_at_budget", "seed_or_repeat").astype(float)
    if method == "morozov":
        patch = c[c.phase == "morozov_no_cutoff"].pivot(
            index="instance", columns="seed_or_repeat", values="best_cost_at_budget"
        )
        assert set(patch.index) == set("NRTUX") and patch.size == 50
        print("Cutoff fix improved", (patch < m.loc[patch.index, patch.columns]).sum().sum())
        m.update(patch)
    costs[method] = m
for arm, rows in x.groupby("arm"):
    costs[arm] = matrix(rows, "elapsed_s_1x_cost")
    print(arm, "scored", costs[arm].count().sum(), "RSS >32 GiB", rows.rss_over_32_gib.sum())


# Treat an absent result or a forbidden (10^18 sentinel) choice as a miss.
def with_misses(m):
    return m.where(m < 1e18, np.inf)


z = pd.DataFrame({k: with_misses(v).median(axis=1) for k, v in costs.items()})
relative = z.rdiv(z.min(axis=1), axis=0)
print(
    "Median costs and scores",
    pd.DataFrame(
        {
            "finite": np.isfinite(z).sum(),
            "wins incl. ties": relative.eq(1).sum(),
            "score": relative.loc[hidden].sum(),
        }
    ).round(5),
)
print("Median saving vs patched Morozov, untied SFT", (1 - med / z.morozov)[free].median())
print("Native finite", "".join(z.index[np.isfinite(z.native)]))
print("Within 1% of best median", (relative.Ours >= 1 / 1.01).sum())
print("Med. ratio to best, W", 1 / relative.Ours.W)
relative.to_csv(out / "scores.csv")
z.to_csv(out / "medians.csv")
pd.DataFrame({"median": med, "lower": lb, "gap_percent": g}).to_csv(out / "gaps.csv")
# Preserve the four-column bound table and the two-row cost/score layout.
columns = ["Ours", "morozov", "uppsala", "aoyama", "lens", "native", "segment"]
with (out / "bounds-rows.tex").open("w") as f, (out / "comparison-rows.tex").open("w") as h:
    for i in letters:
        print(f"{i} & {med[i]:.2e} & {lb[i]:.2e} & {med[i] / lb[i]:.2f}" + r" \\", file=f)
        row = z.loc[i, columns]
        cost = [
            r"\textbf{" + f"{v:.2e}" + "}"
            if v == row.min()
            else (f"{v:.2e}" if np.isfinite(v) else "N/A")
            for v in row
        ]
        score = [f"{relative.loc[i, k]:.2f}" if np.isfinite(row[k]) else "N/A" for k in columns]
        print(r"\multirow{2}{*}{" + i + "} & Cost & " + " & ".join(cost) + r" \\", file=h)
        print(" & Score & " + " & ".join(score) + r" \\", file=h)
        if i != "Y":
            print(r"\cline{1-9}", file=h)

ratio = best("bundle") / node
print("Median paired bundle/node", ratio.loc[sft].median(axis=1).round(5).to_dict())
print("Bundle > 1", (ratio.loc[sft].median(axis=1) > 1).sum())
time = node_trace[node_trace.cost <= node_trace.instance.map(med) * 1.05]
hits = (
    time.groupby(["instance", "seed"])
    .time.min()
    .unstack()
    .reindex(index=sft, columns=seeds)
    .fillna(np.inf)
)
print("Time to 1.05x", hits.median(axis=1).round(2).to_dict())
print("within 60s", (hits.median(axis=1) <= 60).sum())


# Figure settings follow the original plots.ipynb. The data and comparisons
# use the measured reruns, including paired (instance, seed) bundle results.
def style(scale):
    sns.set(style="ticks")
    sns.set_context("paper", font_scale=scale)
    plt.rcParams.update({"font.family": "serif", "pdf.fonttype": 42, "text.usetex": args.tex})
    if args.tex:
        plt.rcParams.update(
            {
                "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage[tt=false,type1=true]{libertine}\usepackage[libertine]{newtxmath}"
            }
        )


def save(grid, name, padding=0):
    grid.figure.savefig(
        out / (name + ".pdf"), bbox_inches="tight", pad_inches=padding, metadata={"CreationDate": None}
    )
    plt.close(grid.figure)


style(1.2)
plot = relative[["Ours", "morozov", "uppsala", "native"]].copy()
plot.columns = ["This paper", "2nd", "3rd", "XLA"]
long = (
    plot.rename_axis("Instance").reset_index().melt("Instance", var_name="Team", value_name="Score")
)
grid = sns.catplot(
    data=long,
    x="Instance",
    y="Score",
    hue="Team",
    kind="point",
    height=1.7,
    aspect=2.2,
    markers=["o", "x", "v", "*"],
    linewidth=1.8,
    markersize=3.2,
    markeredgewidth=1.2,
    errorbar=None,
)
sns.move_legend(grid, "lower center", bbox_to_anchor=(0.52, 0.9), ncol=4, title=None)
grid.figure.tight_layout()
for y in (0.1, 0.5):
    grid.ax.axhline(y, color="black", linestyle="--", alpha=0.8)
grid.figure.tight_layout()
save(grid, "comparison")


def cost_bars(values, name, ylabel, scale, aspect, bottom):
    style(scale)
    data = (
        values.loc[sft]
        .rename_axis("Instance")
        .reset_index()
        .melt("Instance", var_name="Seed", value_name="Ratio")
    )
    grid = sns.catplot(
        data=data,
        x="Instance",
        y="Ratio",
        kind="bar",
        height=1.7,
        aspect=aspect,
        seed=1,
        n_boot=1000,
        errorbar=("ci", 95),
    )
    sns.despine(top=True, right=True)
    grid.ax.set_ylim(bottom=bottom)
    grid.ax.set_ylabel(ylabel)
    if name == "lagrange_vs_node":
        grid.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v + 1:g}"))
    else:
        grid.ax.set_ylim(top=1.27)
    grid.figure.tight_layout()
    grid.figure.subplots_adjust(top=1, bottom=0, right=1, left=0, hspace=0, wspace=0)
    save(grid, name)


cost_bars(ratio - 1, "lagrange_vs_node", "Lagrange / Node Cost", 1.2, 2.7, -0.10)
cost_bars(node.div(lb, axis=0), "gaps", "Cost / LB", 1.4, 2.8, 1)

# Use the original per-iteration time axis, plotted at mean elapsed time.
rounds = pd.read_csv(study / "draco-rounds.csv")
assert not rounds.duplicated(["instance", "seed", "iteration"]).any()
rounds = rounds[rounds.time <= rounds.instance.map(budget)].copy()
group = rounds.groupby(["instance", "iteration"])
rounds["Time (s)"] = group.time.transform("mean")
rounds["Cost / Median Cost"] = rounds.cost / rounds.instance.map(med)
rounds["Instance"] = rounds.instance
rounds = rounds[group.seed.transform("size") == 10]
curves = []
for size, ids, end in [("small", list("AKLMRS"), 85), ("large", list("FJUWXY"), 120)]:
    style(1)
    panel = rounds[rounds.instance.isin(ids) & (rounds["Time (s)"] <= end)]
    assert set(panel.instance) == set(ids)
    curves.append(panel)
    grid = sns.relplot(
        data=panel,
        x="Time (s)",
        y="Cost / Median Cost",
        hue="Instance",
        style="Instance",
        hue_order=ids,
        style_order=ids,
        kind="line",
        markers=True,
        height=1.4,
        aspect=1.9,
        seed=1,
        errorbar=("ci", 95),
        n_boot=1000,
    )
    sns.move_legend(grid, "upper left", bbox_to_anchor=(0.8, 1.05))
    grid.figure.subplots_adjust(top=1, bottom=0, right=1, left=0, hspace=0, wspace=0)
    save(grid, "convergence_" + size)
pd.concat(curves).to_csv(out / "convergence.csv", index=False)

cc = root / "crosscuts/results"
# Recompute the target against the same release used for Fig. 1.
with gzip.open(cc / "convergence.jsonl.gz", "rt") as stream:
    trials = pd.DataFrame([json.loads(line) for line in stream])
assert len(trials) == 320 and (trials.groupby(["pair", "solver", "variant"]).size() == 10).all()


def first_hit(r, multiple):
    target = node.loc[r["pair"][1]].min() * multiple
    return min(
        (
            e["elapsed_s"]
            for e in r["events"]
            if e["cost"] is not None
            and e["cost"] <= target
            and (r["solver"] == "xla" or e["elapsed_s"] <= r["budget_s"])
        ),
        default=np.nan,
    )


trials["hit_5x_s"] = trials.apply(first_hit, axis=1, args=(5,))
trials["hit_1.05x_s"] = trials.apply(first_hit, axis=1, args=(1.05,))
trials[["pair", "solver", "variant", "seed", "hit_5x_s", "hit_1.05x_s"]].to_csv(
    out / "targets.csv", index=False
)
print(
    "Crosscut 5x hits", trials[trials.solver == "xla"].groupby("variant").hit_5x_s.count().to_dict()
)
costs_cc = pd.read_csv(cc / "costs.csv").set_index(["pair", "variant"])
with (out / "crosscut-rows.tex").open("w") as f, (out / "matching-rows.tex").open("w") as h:
    for pair in ("CM", "DN", "EO", "IR"):
        den = med[pair[1]]
        a, b = pair
        print(f"{a} ({b}) & {lb[a]:.2e} & {den:.2e} & {lb[a] / den:.2f}" + r" \\", file=f)
        cells = ["/".join(pair), f"{100 * (lb[a] / den - 1):.1f}"]
        for variant in ("node", "both"):
            r = costs_cc.loc[(pair, variant)]
            assert r.lower <= r.feasible and r.full_bound == lb[a]
            cells += [
                f"{max(0, 100 * (r.lower / den - 1)):.2f}",
                f"{100 * (r.feasible / den - 1):.2f}",
            ]
        print(" & ".join(cells) + r" \\", file=h)

gpu_path = root / "gemma2_sharding_experiment/results/gemma.csv"
gpu = pd.read_csv(gpu_path)
assert (gpu.solve_exit_code == 0).all()
for r in gpu[gpu.replay_status == "measured"].itertuples():
    samples = json.loads(r.samples_ns)
    assert len(samples) == 5 and np.isclose(np.median(samples) / 1e9, r.gpu_median_s)
    if r.workload == "sft":
        assert r.updated_b_matrices == 322 and np.isfinite(r.loss) and np.isfinite(r.gradient_norm)
keys = ["devices", "workload", "crosscuts", "solver", "cutoff_s"]
gg = gpu.groupby(keys)
assert (gg.seed.nunique() == 10).all() and (gg.size() == 10).all()
summary = gg.agg(
    plans=("objective_s", "count"),
    model=("objective_s", "median"),
    timed=("gpu_median_s", "count"),
    runtime=("gpu_median_s", "median"),
    q1=("gpu_median_s", lambda v: v.quantile(0.25)),
    q3=("gpu_median_s", lambda v: v.quantile(0.75)),
)
summary.to_csv(out / "gemma-summary.csv")
print(summary.round(4).to_string())
extra = pd.read_csv(gpu_path.with_name("gemma-sft2-extended.csv"))
assert len(extra) == 80 and extra.gpu_median_s.isna().all()
print(
    "Separate SFT two-device extension (modeled only)",
    extra.groupby(["crosscuts", "cutoff_s"]).objective_s.median().round(4),
)
with (out / "gpu-rows.tex").open("w") as f:
    for devices in (2, 4, 8):
        if devices != 2:
            print(r"\midrule", file=f)
        for wl, label in [("sft", "SFT"), ("inference-short", "512"), ("inference-long", "8,160")]:
            if devices == 4 and wl == "inference-long":
                continue
            for arm, name in [("untied", "Free"), ("exact", "Tied")]:
                trials = [("iopddl", 300), ("cp_sat", 300)]
                if wl == "sft":
                    trials.append(("cp_sat", 3600))
                for solver, t in trials:
                    key = (devices, wl, arm, solver, t)
                    r = summary.loc[key]
                    status = gg.get_group(key).replay_status
                    unmeasured = status.isin(["pending", "no_plan"]).all()
                    assert unmeasured == (devices == 8)
                    cells = [
                        str(devices),
                        label,
                        name,
                        "Ours" if solver == "iopddl" else "XLA",
                        str(t),
                        str(int(r.plans)),
                        f"{r.model:.3f}" if r.plans else "--",
                        "--" if unmeasured else str(int(r.timed)),
                        f"{r.runtime:.3f}" if r.timed else "--",
                    ]
                    print(" & ".join(cells) + r" \\", file=f)


# Node/global sweeps and the paired node/bundle study have distinct runs.
def ablation_checks():
    def inner(name):
        frame = pd.read_json(exp / name)
        return frame[(frame.method != "greedy") & frame.instance.isin(sft)]

    keys = ["instance", "seed"]
    ref = inner("convergence.json").groupby(keys).cost.min().groupby("instance").median()
    control = inner("global_convergence.json")
    first = control[control.iteration == 1].groupby(keys).cost.min()
    last = control.groupby(keys).cost.min()
    ratios = pd.DataFrame({"first": first, "last": last}).div(ref, level="instance", axis=0)
    assert ratios.notna().all().all() and len(ratios) == 220
    ratios.to_csv(out / "global-ablation.csv")
    print("Mean global / node ratios", ratios.groupby("instance").mean().loc[list("KUY")])
    style(1.2)
    bars = (ratios - 1).reset_index().melt(
        id_vars=keys, var_name="Iteration", value_name="excess"
    )
    bars["Iteration"] = bars.Iteration.str.capitalize()
    grid = sns.catplot(
        data=bars, x="instance", y="excess", hue="Iteration", order=sft,
        kind="bar", height=1.7, aspect=2.2, seed=1, n_boot=1000, errorbar=("ci", 95),
        legend_out=False,
    )
    grid.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v+1:g}"))
    grid.set_axis_labels("Instance", "Global / Node Cost")
    grid.ax.set_yticks([0, 0.5, 1, 1.5])
    grid.ax.legend(title="Iteration", loc="upper left", bbox_to_anchor=(0.035, 1.0))
    grid.figure.subplots_adjust(left=0, right=1, top=1, bottom=0)
    save(grid, "global_ablation", padding=0.025)

    passes = pd.read_json(exp / "ablation.json")
    passes = passes[passes.instance.isin(sft)].copy()
    passes["time_bin"] = passes.groupby(["instance", "iteration"]).time.transform("mean")
    rows = passes.loc[passes.groupby(keys + ["iteration"]).before_greedy.idxmin()].copy()
    rows["saving_percent"] = 100 * (1 - rows.after_greedy / rows.before_greedy)
    rows.to_csv(out / "greedy-ablation.csv", index=False)
    print(
        "Mean greedy seconds",
        rows.groupby("instance").greedy_time.mean().round(3).to_dict(),
    )

    assert set(rows.instance) == set(sft)
    assert rows.before_greedy.ge(rows.after_greedy).all()
    style(1.2)
    grid = sns.catplot(
        data=rows, x="instance", y="greedy_time", order=sft, kind="bar",
        height=2, aspect=2.5, seed=1, n_boot=1000, errorbar=("ci", 95),
    )
    grid.set_axis_labels("Instance", "Execution Time (s)")
    grid.figure.tight_layout()
    save(grid, "greedy_times", padding=0.025)
    style(1)
    for size, ids, deadline in [("small", list("AKLMRS"), 85), ("large", list("FJUWXY"), 200)]:
        panel = rows[rows.instance.isin(ids) & (rows.time <= deadline)].rename(
            columns={"instance": "Instance"}
        )
        assert set(panel.Instance) == set(ids)
        grid = sns.relplot(
            data=panel, x="time_bin", y="saving_percent", hue="Instance", style="Instance",
            hue_order=ids, style_order=ids, kind="line", markers=True, height=1.4, aspect=1.9,
            seed=1, n_boot=1000, errorbar=("ci", 95),
        )
        grid.set_axis_labels("Time (s)", "Reduction Percentage")
        sns.move_legend(grid, "upper left", bbox_to_anchor=(0.8, 1.05))
        grid.figure.subplots_adjust(top=1, bottom=0, right=1, left=0, hspace=0, wspace=0)
        save(grid, "ablation_" + size, padding=0.025)


ablation_checks()

# Independent full-graph checks for the two fixed-penalty refinement examples.
checks = json.loads((data / "greedy-witnesses.json").read_text())
cfg = json.loads((root / "lower_bounds/config.json").read_text())
for i, case in checks.items():
    graph = read_problem(root.resolve().parent / "benchmarks", i, cfg["inputs"][i]["sha256"])
    before, after = (evaluate(graph, v) for v in case["assignments"])
    log = dict(term.split("=") for term in case["trace"].split()[1:])
    assert log["dual"] == log["primal"] and log["interrupted"] == "0"
    assert before == int(log["original_before"]) and after == int(log["original_after"])
    print(f"{i} greedy {before} -> {after}, saving {100 * (1 - after / before):.2f}%")

"""Recompute S10 and the ten-seed extension of S11 from exact incumbent events."""

import argparse
from collections import defaultdict
import csv
from decimal import Decimal
import gzip
import json
import shutil
from math import inf, isfinite
from pathlib import Path
from statistics import median

from prepare import CONFIG, PAIRS, PLANS, ROOT, SEEDS
from pricing import solver_for
from trial import HASH, ARMS, HERE, WORK, mapping

RESULTS = HERE / "results"
MATCHES = ("node", "both")


def write(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def references():
    """S10 uses the S4 medians. S11 freezes the best archived exact plan per pair."""
    trace = ROOT / "convergence_and_ablation_experiment/convergence.json"
    runs = defaultdict(dict)
    for row in json.loads(trace.read_text()):
        i, seed = row["instance"], row["seed"]
        if i not in "MNOR" or row["method"] == "greedy":
            continue
        if 0 <= row["time"] <= (240 if i == "R" else 180):
            cost = int(Decimal(row["cost"]))
            runs[i][seed] = min(runs[i].get(seed, inf), cost)
    refs = {}
    for pair in PAIRS:
        free = pair[1]
        if set(runs[free]) != {f"s{s}" for s in SEEDS}:
            raise ValueError(f"Missing original seed for {free}")
        refs[pair] = (int(median(runs[free].values())), CONFIG["inputs"][free]["cost"])
    return refs


def collect(dest, reuse=False):
    """Keep the original event times and exact costs without repeating full vectors."""
    if dest.resolve() == RESULTS.resolve():
        raise ValueError("Collect fresh runs into a separate --results directory")
    dest.mkdir(parents=True, exist_ok=True)
    models = {}
    for pair in PAIRS:
        for variant, stats in json.loads((WORK / "inputs" / f"{pair}.json").read_text()).items():
            models[pair, variant] = dict(pair=pair, variant=variant, **stats)
    records = []
    if reuse:
        archived = {(r["pair"], r["variant"]): r["sha256"] for r in read(RESULTS / "graphs.csv")}
        if archived != {k: v["sha256"] for k, v in models.items()}:
            raise ValueError("Graph changes prevent reuse of the archived bounds and IOPDDL trials")
        with gzip.open(RESULTS / "convergence.jsonl.gz", "rt") as stream:
            records = [r for r in map(json.loads, stream) if r["solver"] == "iopddl"]
        for r in records:
            if (r["model_sha256"] != archived[r["pair"], r["variant"]]
                    or r["binary_sha256"] != HASH["iopddl"] or r["exit_code"]):
                raise ValueError("Unexpected archived IOPDDL trial")
    for solver in (("xla",) if reuse else ARMS):
        for task in range(160):
            pair, variant, seed = mapping(solver, task)
            folder = WORK / "runs" / solver / pair / variant / str(seed)
            rec = json.loads((folder / "result.json").read_text())
            if (rec["solver"], rec["pair"], rec["variant"], rec["seed"]) != (
                solver,
                pair,
                variant,
                seed,
            ):
                raise ValueError(f"Wrong trial in {folder}")
            if rec["model_sha256"] != models[pair, variant]["sha256"] or rec["exit_code"]:
                raise ValueError(f"Incorrect input or failed run in {folder}")
            if solver == "xla" and "setup_s" not in rec:
                raise ValueError(f"Missing XLA solve clock in {folder}")
            if len(rec["cpus"]) != 8 or rec["budget_s"] != (
                600 if solver == "xla" else (120 if pair == "IR" else 60)
            ):
                raise ValueError(f"Wrong trial budget in {folder}")
            rec.pop("origin")
            records.append(rec)
    xla = [r for r in records if r["solver"] == "xla"]
    if len({r["binary_sha256"] for r in xla}) != 1 or any(
        not r.get("ortools", "").startswith("9.12.") for r in xla
    ):
        raise ValueError("Expected one OR-Tools 9.12 executable")
    write(dest / "graphs.csv", list(models.values()))
    events = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in records)
    (dest / "convergence.jsonl.gz").write_bytes(gzip.compress(events.encode(), mtime=0))
    if reuse:
        for name in ("bounds.csv", "bound_history.csv"):
            shutil.copyfile(RESULTS / name, dest / name)
        return
    collect_bounds(dest)


def collect_bounds(dest):
    bounds, traces = [], []
    for pair in PAIRS:
        for variant in MATCHES:
            folder = WORK / "bounds" / f"{pair}-{variant}"
            result = json.loads((folder / "result.json").read_text())
            if (result["pair"], result["variant"]) != (pair, variant):
                raise ValueError(f"Wrong bound in {folder}")
            # The original CP-SAT job files predate the solver field.
            result.setdefault("solver", "cp_sat")
            if result["solver"] != solver_for(pair, variant):
                raise ValueError(f"Wrong bound solver in {folder}")
            history = [json.loads(s) for s in (folder / "bounds.jsonl").read_text().splitlines()]
            last = 0
            for event in history:
                if not (last < event["lower"] <= result["upper"] and 0 <= event["seconds"] <= 3600):
                    raise ValueError(f"Invalid dual in {folder}")
                last = event["lower"]
                traces.append(dict(pair=pair, variant=variant, **event))
            if last != result["lower"] or result["best_s"] != history[-1]["seconds"]:
                raise ValueError(f"Inconsistent checkpoints in {folder}")
            bounds.append(result)
    write(dest / "bounds.csv", bounds)
    write(dest / "bound_history.csv", traces)


def summarize(record, target):
    """S11 timing includes setup. Also retain both clocks at 300 and 600 s."""
    xla = record["solver"] == "xla"
    valid = [(e["elapsed_s"], e["cost"]) for e in record["events"] if e["cost"] is not None]
    setup = record.get("setup_s", 0)

    def by(deadline):
        return min((c for t, c in valid if 0 <= t <= deadline), default=None)

    def hit(percent=None):
        return min(
            (t for t, c in valid if percent is None or 100 * c <= percent * target), default=None
        )

    # Count the finish of a backend-limited XLA run for the original S11 metric.
    # The strict checkpoints below do not grant any time for shutdown.
    if not xla:
        valid = [(t, c) for t, c in valid if 0 <= t <= record["budget_s"]]
    cost = by(inf)
    rss = record["peak_rss_kib"]
    return dict(
        solver=record["solver"],
        pair=record["pair"],
        variant=record["variant"],
        seed=record["seed"],
        job=record["job"],
        host=record["host"],
        status=record["status"],
        budget_s=record["budget_s"],
        wall_s=record["wall_s"],
        xla_setup_s=setup if xla else None,
        peak_rss_gib=round(rss / 2**20, 4) if rss else None,
        above_32_gib=rss > 32 * 2**20 if rss else None,
        target_base=target,
        events=len(record["events"]),
        rejected=sum(e["cost"] is None for e in record["events"]),
        first_s=hit(),
        hit_5x_s=hit(500),
        hit_1_5x_s=hit(150),
        hit_1_1x_s=hit(110),
        hit_1_05x_s=hit(105),
        cost=cost,
        ratio=cost / target if cost is not None else None,
        wall_300=by(300) if xla else None,
        wall_600=by(600) if xla else None,
        solve_300=by(setup + 300) if xla else None,
        solve_600=by(setup + 600) if xla else None,
    )


def aggregate(trials):
    """Each missed target contributes infinity before taking the ten-seed median."""
    if len(trials) != len(SEEDS) or {r["seed"] for r in trials} != set(SEEDS):
        raise ValueError("Incomplete or duplicated seed set")
    row = {k: trials[0][k] for k in ("pair", "solver", "variant", "target_base")}
    row["above_32_gib"] = sum(bool(t["above_32_gib"]) for t in trials)
    row["best_cost"] = min((t["cost"] for t in trials if t["cost"] is not None), default=None)
    for key in (
        "first_s",
        "hit_5x_s",
        "hit_1_5x_s",
        "hit_1_1x_s",
        "hit_1_05x_s",
        "cost",
        "ratio",
        "wall_300",
        "wall_600",
        "solve_300",
        "solve_600",
    ):
        numbers = [t[key] if t[key] is not None else inf for t in trials]
        value = median(numbers)
        row[key] = value if isfinite(value) else None
        row[key + "_hits"] = sum(map(isfinite, numbers))
    return row


def table(title, columns, rows):
    return [
        title,
        "",
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] + ["---:"] * (len(columns) - 1)) + " |",
        *["| " + " | ".join(row) + " |" for row in rows],
        "",
    ]


def report(dest):
    refs = references()
    original = {
        r["instance"]: int(r["lower_bound"]) for r in read(ROOT / "lower_bounds/bounds.csv")
    }
    reduced = {(r["pair"], r["variant"]): r for r in read(dest / "bounds.csv")}
    groups = defaultdict(list)
    with gzip.open(dest / "convergence.jsonl.gz", "rt") as stream:
        for line in stream:
            record = json.loads(line)
            key = record["solver"], record["pair"], record["variant"]
            groups[key].append(summarize(record, refs[record["pair"]][1]))
    expected = {(solver, p, v) for solver, arms in ARMS.items() for p in PAIRS for v in arms}
    if set(groups) != expected or set(reduced) != {(p, v) for p in PAIRS for v in MATCHES}:
        raise ValueError("Incomplete study")
    summary = {k: aggregate(v) for k, v in groups.items()}
    for (pair, variant), bound in reduced.items():
        if bound["solver"] != solver_for(pair, variant):
            raise ValueError(f"Wrong solver for {pair}-{variant}")
        if bound["solver"] == "toulbar":
            if (
                int(bound["initial_upper"]) != PLANS[f"{pair}-{variant}"]["cost"]
                or bound["plan_seed"]
            ):
                raise ValueError(f"{pair} {variant}: expected the saved S10 plan")
            continue
        trials = groups["iopddl", pair, variant]
        hints = [(t["cost"], t["seed"]) for t in trials if t["cost"] is not None]
        if min(hints) != (int(bound["initial_upper"]), int(bound["plan_seed"])):
            raise ValueError(f"{pair} {variant}: the bound job used a different incumbent")
    write(dest / "trials.csv", [r for g in groups.values() for r in g])
    write(dest / "medians.csv", list(summary.values()))

    def fmt(number, suffix=""):
        return "—" if number is None else f"{number:.2f}{suffix}"

    def metrics(pair, solver, variant):
        r = summary[solver, pair, variant]
        if solver == "xla":
            return " / ".join([fmt(r["first_s"]), fmt(r["hit_5x_s"]), fmt(r["ratio"], "×")])
        return " / ".join(fmt(r[k]) for k in ("hit_1_5x_s", "hit_1_1x_s", "hit_1_05x_s"))

    costs, xla, ours, checkpoints, inputs = [], [], [], [], []
    for pair in PAIRS:
        label = "/".join(pair)
        reference, target = refs[pair]
        row = [label, f"{100 * (original[pair[0]] / reference - 1):.1f}%"]
        for variant in MATCHES:
            b = reduced[pair, variant]
            dual = max(int(b["lower"]), original[pair[1]])
            saved = PLANS.get(f"{pair}-{variant}", {}).get("cost")
            feasible = min(
                [int(b["upper"]), saved if saved is not None else inf]
                + [
                    t["cost"]
                    for m in ARMS
                    for t in groups[m, pair, variant]
                    if t["cost"] is not None
                ]
            )
            if dual > feasible:
                raise ArithmeticError(f"Bound contradicts a feasible cost on {pair}-{variant}")
            row.append(
                f"{max(0, 100 * (dual / reference - 1)):.2f}% / {100 * (feasible / reference - 1):.2f}%"
            )
            inputs.append(
                dict(
                    pair=pair,
                    variant=variant,
                    median_reference=reference,
                    target_reference=target,
                    full_bound=original[pair[0]],
                    inherited=original[pair[1]],
                    cp_sat=int(b["lower"]) if b["solver"] == "cp_sat" else None,
                    toulbar=int(b["lower"]) if b["solver"] == "toulbar" else None,
                    saved_plan=saved,
                    lower=dual,
                    feasible=feasible,
                )
            )
        costs.append(row)
        arms = ("full", "node", "both", "oracle")
        xla.append([label] + [metrics(pair, "xla", v) for v in arms])
        ours.append([label] + [metrics(pair, "iopddl", v) for v in ARMS["iopddl"]])
        checkpoints.append(
            [label]
            + [
                " / ".join(
                    fmt(summary["xla", pair, v][key] / target, "×")
                    if summary["xla", pair, v][key] is not None
                    else "—"
                    for key in ("wall_300", "wall_600")
                )
                for v in arms
            ]
        )
    write(dest / "costs.csv", inputs)
    headers = ["Pair", "Full", "Node match", "Node + resharding", "Oracle"]
    text = [
        "# Crosscut results",
        "",
        "[Methods and reproduction](../README.md) · [Convergence curves](convergence.pdf) · "
        "[Exact costs](costs.csv) · [Per-seed results](trials.csv)",
        "",
        "S10 uses the original unrestricted median cost. Each reduced cell shows the "
        "proven increase (floored at zero) / change in the best feasible cost. "
        "Negative changes mean the plan beats the historical median. "
        "These two statistics are not interval endpoints.",
        "",
    ]
    text += table("## S10 · Cost increase", headers[:-1], costs)
    text += [
        "S11 uses the best archived unrestricted plan per pair. All entries use ten seeds. "
        "Misses count as infinite before taking medians. A dash means no finite median.",
        "",
    ]
    text += table(
        "## S11 · Native XLA, first plan (s) / 5× target (s) / final cost ratio", headers, xla
    )
    counts = []
    for pair in PAIRS:
        entries = [summary["xla", pair, v] for v in arms]
        counts.append(
            ["/".join(pair)] + [f"{r['cost_hits']} / {r['hit_5x_s_hits']}" for r in entries]
        )
    text += table(
        "## XLA · Seeds with a feasible plan / seeds reaching 5× (out of ten)", headers, counts
    )
    text += table(
        "## XLA · Cost ratio after 300 / 600 seconds including startup", headers, checkpoints
    )
    text += table(
        "## S11 · IOPDDL, times to 1.5× / 1.1× / 1.05× (s)",
        ["Pair", "Node match", "Node + resharding", "Oracle", "No Crosscuts"],
        ours,
    )
    (dest / "tables.md").write_text("\n".join(text))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xla-only", action="store_true", help="Reuse archived IOPDDL runs and bounds")
    parser.add_argument("--collect", action="store_true", help="Export fresh work files first")
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args()
    if args.collect or args.xla_only:
        collect(args.results, args.xla_only)
    report(args.results)

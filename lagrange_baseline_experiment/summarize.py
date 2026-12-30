#!/usr/bin/env python3
import argparse
import csv
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--work", action="store_true", help="Summarize fresh wheel runs")
DATA = ROOT / "work" if parser.parse_args().work else ROOT
RESULTS = DATA / "results"
RESULTS.mkdir(exist_ok=True)

configs = [line.split("\t")[0] for line in (ROOT / "configs.tsv").read_text().splitlines() if line]
instances = [line.split("\t")[0] for line in (ROOT / "instances.tsv").read_text().splitlines() if line]
seeds = [int(line) for line in (ROOT / "seeds.txt").read_text().splitlines() if line]

cost_re = re.compile(r"^# Cost:\s+([0-9.eE+-]+).*?\s([0-9.]+) s(?:\s|$)")
trace_prefix = "# TRACE "

def fields(line):
    return dict(re.findall(r"([A-Za-z0-9_]+)=([^ ]+)", line))

def number(value, default=math.nan):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default

def integer(value, default=-1):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default

def read_archive():
    with (RESULTS / "per_run.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for field in ("exit_code", "seed", "has_valid_incumbent", "trace_events"):
            row[field] = int(row[field])
        for field in ("final_feasible_cost", "time_to_final_s"):
            row[field] = float(row[field])
    keys = {(r["config"], r["instance"], r["seed"]) for r in rows}
    expected = {(c, i, seed) for c in configs for i in instances for seed in seeds}
    if keys != expected or len(rows) != len(expected):
        raise ValueError("Incomplete or duplicated published runs")
    return rows


if DATA == ROOT:
    runs = read_archive()
else:
    runs, events, rounds = [], [], []
    budgets = {i: int(total) for i, total, _ in
               (line.split() for line in (ROOT / "instances.tsv").read_text().splitlines() if line)}
    for config in configs:
        for instance in instances:
            for seed in seeds:
                rel_log = Path("raw") / config / instance / f"seed-{seed}.log"
                log = DATA / rel_log
                status_file = DATA / "status" / config / instance / f"seed-{seed}.status"
                status = fields(status_file.read_text(errors="replace").replace("\n", " ")) if status_file.exists() else {}
                exit_code = integer(status.get("exit_code"))
                improvements = []
                incumbent = math.inf
                per_round = defaultdict(list)
                trace_count = 0
                if log.exists():
                    for line in log.read_text(errors="replace").splitlines():
                        match = cost_re.match(line)
                        if match:
                            cost, elapsed = map(float, match.groups())
                            improvements.append((cost, elapsed))
                            if 0 <= elapsed <= budgets[instance] and cost < min(incumbent, 1e18):
                                incumbent = cost
                                events.append(dict(config=config, instance=instance, seed=seed,
                                                   time=elapsed, cost=int(cost)))
                        if line.startswith(trace_prefix):
                            trace_count += 1
                            if config == "node":
                                trace = fields(line)
                                if int(trace["worker"]) >= 0 and int(trace["incumbent_valid"]):
                                    per_round[int(trace["iteration"])].append(
                                        (float(trace["elapsed"]), float(trace["incumbent"])))
                for iteration, values in sorted(per_round.items()):
                    rounds.append(dict(instance=instance, seed=seed, iteration=iteration,
                                       time=max(t for t, _ in values), cost=min(c for _, c in values)))
                valid_improvements = [(cost, time) for cost, time in improvements if math.isfinite(cost) and cost < 1e20]
                best = min(valid_improvements, default=(math.nan, math.nan), key=lambda item: item[0])
                runs.append({
                    "config": config, "instance": instance, "seed": seed,
                    "exit_code": exit_code,
                    "final_feasible_cost": best[0],
                    "time_to_final_s": best[1],
                    "has_valid_incumbent": int(math.isfinite(best[0])),
                    "trace_events": trace_count,
                    "log": str(rel_log),
                })

def write_csv(path, rows, columns):
    if DATA == ROOT:
        # Check the published tables without rewriting platform-specific rounding.
        with path.open(newline="") as stream:
            for i, (saved, row) in enumerate(zip(csv.DictReader(stream), rows, strict=True), 2):
                for field in columns:
                    value = row[field]
                    if isinstance(value, float) and math.isclose(value, float(saved[field]), rel_tol=1e-14):
                        continue
                    if str(value) != saved[field]:
                        raise ValueError(f"{path}:{i} mismatch in {field}")
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

if DATA != ROOT:
    write_csv(RESULTS / "per_run.csv", runs, list(runs[0]))
    write_csv(RESULTS / "incumbents.csv", events, ["config", "instance", "seed", "time", "cost"])
    write_csv(RESULTS / "rounds.csv", rounds, ["instance", "seed", "iteration", "time", "cost"])

per_instance = []
grouped = defaultdict(list)
for row in runs:
    if row["has_valid_incumbent"]:
        grouped[(row["config"], row["instance"])].append(row["final_feasible_cost"])
for config in configs:
    for instance in instances:
        values = grouped[(config, instance)]
        per_instance.append({
            "config": config,
            "instance": instance,
            "valid_runs": len(values),
            "mean_cost": sum(values) / len(values) if values else math.nan,
            "median_cost": statistics.median(values) if values else math.nan,
            "min_cost": min(values) if values else math.nan,
            "max_cost": max(values) if values else math.nan,
            "stdev_cost": statistics.stdev(values) if len(values) > 1 else 0.0 if values else math.nan,
        })
write_csv(RESULTS / "per_instance.csv", per_instance, list(per_instance[0]))

lookup = {(r["config"], r["instance"], r["seed"]): r["final_feasible_cost"]
          for r in runs if r["has_valid_incumbent"]}
ratios = []
for instance in instances:
    paired = [(lookup.get(("bundle", instance, seed)), lookup.get(("node", instance, seed))) for seed in seeds]
    paired = [(bundle, node) for bundle, node in paired if bundle is not None and node is not None]
    ratio_values = [bundle / node for bundle, node in paired]
    ratios.append({
        "instance": instance,
        "pairs": len(paired),
        "bundle_wins": sum(bundle < node for bundle, node in paired),
        "ties": sum(bundle == node for bundle, node in paired),
        "node_wins": sum(bundle > node for bundle, node in paired),
        "geomean_bundle_over_node": math.exp(sum(map(math.log, ratio_values)) / len(ratio_values)) if ratio_values else math.nan,
        "median_bundle_over_node": statistics.median(ratio_values) if ratio_values else math.nan,
    })
write_csv(RESULTS / "bundle_vs_node.csv", ratios, list(ratios[0]))

expected = len(configs) * len(instances) * len(seeds)
valid = sum(row["has_valid_incumbent"] for row in runs)
if DATA == ROOT:
    print(f"Verified published summaries for {len(runs)} runs")
    raise SystemExit(0)
observed = sum((DATA / row["log"]).exists() for row in runs)
failed = sum(row["exit_code"] not in (-1, 0, 124, 143) for row in runs)
summary = (
    f"expected_runs={expected}\nobserved_logs={observed}\nmissing_runs={expected - observed}\n"
    f"valid_runs={valid}\nfailed_runs={failed}\n"
)
print(summary, end="")

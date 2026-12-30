"""Reduce a complete paired Draco study using its run table and solver logs."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
import re

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("study", type=Path, help="Study containing results/per_run.csv and raw logs")
parser.add_argument("--out", type=Path, default=Path("draco-results"))
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write(name, rows):
    with (args.out / name).open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def key(row):
    return row["config"], row["instance"], row["seed"]


runs, events, rounds = [], [], []
cost_line = re.compile(r"^# Cost:\s+([0-9.eE+-]+).*?\s([0-9.]+) s")
for row in read(args.study / "results/per_run.csv"):
    method, instance, seed = key(row)
    runs.append({k: v for k, v in row.items() if k != "log"})
    path = args.study / row["log"]
    per_round = defaultdict(list)
    budget = 60 * (1 + (ord(instance) - 65) // 5)
    best = float("inf")
    with path.open() as stream:
        for line in stream:
            if match := cost_line.match(line):
                cost, t = map(float, match.groups())
                if 0 <= t <= budget and cost < min(best, 1e18):
                    events.append(dict(config=method, instance=instance, seed=seed, time=t, cost=int(cost)))
                    best = cost
            if method == "node" and line.startswith("# TRACE "):
                fields = dict(term.split("=", 1) for term in line.split()[2:] if "=" in term)
                if int(fields["worker"]) >= 0 and int(fields["incumbent_valid"]):
                    per_round[int(fields["iteration"])].append(
                        (float(fields["elapsed"]), float(fields["incumbent"])))
    if best != float(row["final_feasible_cost"]):
        raise ValueError(f"Incorrect final cost in {path}")
    for iteration, values in per_round.items():
        rounds.append(dict(instance=instance, seed=seed, iteration=iteration,
                           time=max(t for t, _ in values), cost=min(c for _, c in values)))

if len(runs) != 500 or len(set(map(key, runs))) != 500 or any(int(r["exit_code"]) for r in runs):
    raise ValueError("Incomplete paired campaign")
rounds.sort(key=lambda r: (r["instance"], int(r["seed"]), int(r["iteration"])))
write("draco-runs.csv", runs)
write("draco-incumbents.csv", events)
write("draco-rounds.csv", rounds)

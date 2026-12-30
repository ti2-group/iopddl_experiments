"""Combine the Draco release study with the matched W trials at 12 seconds."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
import re

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("study", nargs="?", type=Path,
                    help="Draco study with results/per_run.csv and raw logs for the other 24 graphs")
parser.add_argument("--out", type=Path, default=Path("draco-results"))
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
archive = root / "results/exclusive"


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


paired = {key(r): r for r in read(root / "results/per_run.csv") if r["instance"] == "W"}
if len(paired) != 20:
    raise ValueError("Expected 20 W runs")
source = args.study / "results/per_run.csv" if args.study else archive / "draco-runs.csv"
runs, events, rounds = [], [], []
cached = defaultdict(list)
if not args.study:
    for row in read(archive / "draco-incumbents.csv"):
        if row["instance"] != "W":
            cached[key(row)].append(row)
    rounds = [row for row in read(archive / "draco-rounds.csv") if row["instance"] != "W"]

cost_line = re.compile(r"^# Cost:\s+([0-9.eE+-]+).*?\s([0-9.]+) s")
for original in read(source):
    method, instance, seed = key(original)
    row = paired[key(original)] if instance == "W" else original
    runs.append({k: v for k, v in row.items() if k != "log"})
    if instance != "W" and not args.study:
        events.extend(cached[key(row)])
        continue
    path = (root if instance == "W" else args.study) / row["log"]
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

"""Reduce the Draco public_release_20260910 logs without copying host paths."""

import argparse
import csv
import re
from pathlib import Path

import pandas as pd

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("study", type=Path)
p.add_argument("--out", type=Path, default=Path("draco-results"))
args = p.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
results = args.study / "results"
records = []
runs = pd.read_csv(results / "per_run.csv")
assert len(runs) == 500 and runs.exit_code.eq(0).all()
pattern = re.compile(r"^# Cost:\s+([0-9.eE+-]+).*?\s([0-9.]+) s")
for row in runs.itertuples():
    best = float("inf")
    budget = 60 * (1 + (ord(row.instance) - 65) // 5)
    with (args.study / row.log).open() as log:
        for line in log:
            m = pattern.match(line)
            if not m:
                continue
            cost, t = map(float, m.groups())
            if t <= budget and cost < min(best, 1e18):
                records.append((row.config, row.instance, row.seed, t, int(cost)))
                best = cost
    assert best == row.final_feasible_cost, row.log
with (args.out / "draco-incumbents.csv").open("w") as stream:
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["config", "instance", "seed", "time", "cost"])
    writer.writerows(records)
runs.drop(columns="log").to_csv(args.out / "draco-runs.csv", index=False)
d = pd.read_csv(results / "convergence.csv")
# The publication solver numbers penalty rounds and assigns negative IDs
# to auxiliary workers. Keep only the weight-batch workers in the curves.
node = d.query('config=="node" and worker>=0 and incumbent_valid==1')
rounds = node.groupby(["instance", "seed", "iteration"], as_index=False).agg(
    time=("time", "max"), cost=("incumbent_cost", "min")
)
rounds.to_csv(args.out / "draco-rounds.csv", index=False)

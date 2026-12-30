"""Read both archived cost lines and the installed solver's round traces."""

import argparse
import json
from pathlib import Path
import re

COST = re.compile(
    r"^# Cost: (\S+) \((.*?)\) ([\d.]+) s(?: \(?iteration: (\d+)\)?| method=\w+)"
)
ROUND = re.compile(r"^# (?:NODE|GLOBAL)_ROUND iteration=(\d+)")


def parse_log_file(file_path):
    results = []
    iteration = 1
    with open(file_path) as stream:
        for line in stream:
            if not line.startswith("#"):
                continue
            if complete := ROUND.match(line):
                iteration = int(complete[1]) + 1
            if match := COST.match(line):
                results.append(dict(cost=f"{float(match[1]):.8e}", method=match[2],
                                    time=float(match[3]), iteration=int(match[4] or iteration)))
    return results


def read_all_results(base_path, *, global_weights=False):
    suffix = "_global_solver.out" if global_weights else "_solver.out"
    results = []
    for path in sorted(Path(base_path).glob(f"s[0-9]*/[A-Y]{suffix}")):
        for row in parse_log_file(path):
            results.append(dict(instance=path.name[0], seed=path.parent.name, **row))
    return results


def main(global_weights=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=Path.cwd())
    args = parser.parse_args()
    rows = read_all_results(args.directory, global_weights=global_weights)
    if not rows:
        parser.error(f"No cost records in {args.directory}")
    name = "global_convergence.json" if global_weights else "convergence.json"
    (args.directory / name).write_text(json.dumps(rows))

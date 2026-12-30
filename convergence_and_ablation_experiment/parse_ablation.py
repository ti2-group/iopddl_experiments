"""Extract per-pass greedy measurements from node-penalty runs."""

import argparse
import json
from pathlib import Path
import re

NUMBER = r"[0-9.]+(?:[eE][+-]?[0-9]+)?"
PASS = re.compile(
    rf"^# Solver time:({NUMBER}), Greedy time: ({NUMBER}), before greedy: (\d+), "
    rf"after greedy: (\d+) in iteration: (\d+) after: ({NUMBER}) s$"
)


def parse_log_file(file_path):
    # The original archive counted only decimal-form records followed
    # by another line. Keep its non-W rows reproducible. rc11 traces have
    # a worker record for every completed pass, including the final one.
    with Path(file_path).open() as stream:
        lines = stream.readlines()
    legacy = any(line.startswith("# Cost:") and "(iteration:" in line for line in lines)
    records = []
    for line in (lines[:-1] if legacy else lines):
        if match := PASS.match(line):
            if legacy and not all(re.fullmatch(r"\d+\.\d+", match[i]) for i in (1, 2, 6)):
                continue
            records.append(dict(
                solver_time=float(match[1]), greedy_time=float(match[2]),
                before_greedy=int(match[3]), after_greedy=int(match[4]),
                iteration=int(match[5]), time=float(match[6]),
            ))
    return records


def read_all_results(base_path):
    rows = []
    for path in sorted(Path(base_path).glob("s[0-9]*/[A-Y]_solver.out")):
        for row in parse_log_file(path):
            if row["before_greedy"] <= 10**17:
                rows.append(dict(instance=path.name[0], seed=path.parent.name, **row))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=Path.cwd())
    args = parser.parse_args()
    rows = read_all_results(args.directory)
    if not rows:
        parser.error("No greedy pass records found. Run the node solver with --trace-greedy.")
    (args.directory / "ablation.json").write_text(json.dumps(rows))

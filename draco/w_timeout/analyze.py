"""Summarize paired W runs from the published solver's incumbent log."""
import csv
import os
import re
import statistics
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PUBLISHED = ROOT.parents[1] / "lagrange_baseline_experiment"
OUTPUT = Path(os.environ.get("IOPDDL_W_OUT", ROOT / "output")).resolve()
BUDGETS = (12, 30)
COST_LINE = re.compile(
    r"^# Cost:\s+([0-9.eE+-]+)\s+\([^)]*\)\s+([0-9.]+) s\s"
    r"method=(\w+) hard_violations=0\s*$"
)


def read_incumbents(log, method):
    incumbents = []
    for line in log.read_text().splitlines():
        match = COST_LINE.fullmatch(line)
        if match and match[3] == method:
            incumbents.append((Decimal(match[2]), Decimal(match[1])))
    return incumbents


def run_metrics(method, seed, budget):
    stem = OUTPUT / "raw" / f"{method}-s{seed}-t{budget}"
    if not stem.with_suffix(".status").exists():
        return {"status": "pending", "first_s": None, "final_cost": None}
    status = int(stem.with_suffix(".status").read_text())
    if status != 0:
        return {"status": f"exit_{status}", "first_s": None, "final_cost": None}
    incumbents = read_incumbents(stem.with_suffix(".log"), method)
    if not incumbents:
        return {"status": "no_incumbent", "first_s": None, "final_cost": None}
    return {
        "status": "valid",
        "first_s": min(time for time, _ in incumbents),
        "final_cost": min(cost for _, cost in incumbents),
    }


def main():
    seeds = (PUBLISHED / "seeds.txt").read_text().split()
    methods = [line.split()[1] for line in (PUBLISHED / "configs.tsv").read_text().splitlines()]
    columns = ["status", "first_s", "final_cost"]
    rows = []
    for method in methods:
        for seed in seeds:
            pair = {budget: run_metrics(method, seed, budget) for budget in BUDGETS}
            row = {"method": method, "seed": seed}
            for budget, metrics in pair.items():
                row.update({f"{column}_{budget}": metrics[column] for column in columns})
            if all(metrics["status"] == "valid" for metrics in pair.values()):
                row["first_s_delta_12_minus_30"] = pair[12]["first_s"] - pair[30]["first_s"]
                row["final_cost_delta_pct_12_vs_30"] = (
                    100 * (pair[12]["final_cost"] / pair[30]["final_cost"] - 1)
                )
            rows.append(row)

    paired_columns = ["first_s_delta_12_minus_30", "final_cost_delta_pct_12_vs_30"]
    fieldnames = ["method", "seed"] + [
        f"{column}_{budget}" for budget in BUDGETS for column in columns
    ] + paired_columns
    with (OUTPUT / "paired_results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    finished = sum(row[f"status_{budget}"] != "pending" for row in rows for budget in BUDGETS)
    print(f"Finished runs: {finished}/{len(rows) * len(BUDGETS)}")
    for method in methods:
        print(method)
        method_rows = [row for row in rows if row["method"] == method]
        for budget in BUDGETS:
            times = [row[f"first_s_{budget}"] for row in method_rows if row[f"status_{budget}"] == "valid"]
            costs = [row[f"final_cost_{budget}"] for row in method_rows if row[f"status_{budget}"] == "valid"]
            summary = f"  {budget}s: {len(times)}/{len(seeds)} valid"
            if times:
                summary += (f", median first incumbent {statistics.median(times):.2f}s"
                            f", median final cost {statistics.median(costs):.8e}")
            print(summary)
        for column, unit in zip(paired_columns, ["s", "%"]):
            deltas = [row[column] for row in method_rows if column in row]
            if deltas:
                print(f"  {column}: median {statistics.median(deltas):+.3f}{unit}; "
                      f"12s better/tied/worse {sum(d < 0 for d in deltas)}/"
                      f"{sum(d == 0 for d in deltas)}/{sum(d > 0 for d in deltas)}")


if __name__ == "__main__":
    main()

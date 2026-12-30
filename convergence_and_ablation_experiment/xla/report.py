"""Report all expected OpenXLA trials and score the validated deadline checkpoints."""
import argparse
import csv
import json
import re
from collections import Counter
from decimal import Decimal
from statistics import median

from run import ARMS, ROOT, OUTPUT, SEEDS, INSTANCES, budget, trial


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else {}


def write(name, rows):
    with (OUTPUT / name).open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def audit(arm, task, require_912=False):
    instance, seed = trial(task)
    folder = OUTPUT / "runs" / arm / instance / str(seed)
    result = read_json(folder / "result.json")
    info = result or read_json(folder / "process.json") or read_json(folder / "launch.json")
    status = result.get("native", {}).get("status")
    parameters = info.get("parameters") or ""
    if not result:
        status = "MISSING_RESULT"
    elif result["exit_code"] or not status:
        status = "PROCESS_ERROR"
    elif require_912 and not info.get("ortools", "").startswith("9.12."):
        raise ValueError(f"Unexpected OR-Tools version in {folder}")
    elif (info["seed"] != seed or info["instance"] != instance or info["arm"] != arm
          or not info["encoding_logged"] or info["limit_s"] != budget(instance) * max(ARMS[arm])
          or len(info["cpus"]) != 8 or not info["peak_rss_kib"]
          or not re.search(rf"\brandom_seed: {seed}\b", parameters)
          or "num_workers: 8" not in parameters or info["truncated"]):
        status = "CHECK_LOG"
    peak = info.get("peak_rss_kib")
    cgroup = info.get("cgroup_peak_bytes")
    row = dict(instance=instance, seed=seed, arm=arm, status=status,
               budget_s=budget(instance), limit_s=budget(instance) * max(ARMS[arm]),
               setup_s=info.get("setup_s"), elapsed_s=info.get("elapsed_s"),
               callbacks=info.get("callbacks"), invalid=info.get("invalid"),
               peak_rss_gib=peak / 2**20 if peak else None,
               rss_over_32_gib=info.get("over_32_gib"),
               cgroup_peak_gib=cgroup / 2**30 if cgroup else None,
               cgroup_over_32_gib=cgroup > 32 * 2**30 if cgroup else None)
    if require_912:
        row.update(ortools=info.get("ortools"), binary_sha256=info.get("binary_sha256"))
    for clock in ("solve_s", "elapsed_s"):
        for m in (1, 2):
            key = f"{clock}_{m}x"
            event = result.get("checkpoints", {}).get(key) or {}
            row[key + "_cost"] = event.get("cost")
            row[key + "_time"] = event.get(clock)
    return row


def summary(group, clock, multiple, ref, bound):
    field = f"{clock}_{multiple}x_cost"
    costs = [r[field] for r in group if r[field] is not None]
    valid_runs = [r for r in group if r["status"] in
                  {"OPTIMAL", "FEASIBLE", "NO_SOLUTION_RETURNED"}]
    # Ten-seed median with absent incumbents valued at infinity.
    med = None
    if len(valid_runs) == len(SEEDS) and len(costs) >= 6:
        med = median(Decimal(c) for c in sorted(costs)[4:6])
    ref_cost = Decimal(ref["node_median"])
    return dict(instance=ref["instance"], arm=group[0]["arm"], clock=clock,
                multiple=multiple, deadline_s=int(ref["budget_s"]) * multiple,
                clean_trials=len(valid_runs), feasible=len(costs),
                node_median=ref_cost, lower_bound=int(bound["lower_bound"]),
                lower_bound_solver=bound["solver"],
                best=min(costs, default=None), median=med,
                median_over_node=float(med / ref_cost) if med is not None else None,
                within_one_percent=sum(100*c <= 101*ref_cost for c in costs),
                rss_measured=sum(r["peak_rss_gib"] is not None for r in group),
                rss_over_32_gib=sum(r["rss_over_32_gib"] is True for r in group),
                max_rss_gib=max((r["peak_rss_gib"] for r in group if r["peak_rss_gib"]), default=None))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--native-only", action="store_true")
    native = parser.parse_args().native_only
    arms = {"native": ARMS["native"]} if native else ARMS
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = [audit(arm, task, native) for arm in arms
            for task in range(len(SEEDS) * len(INSTANCES))]
    if native and len({r["binary_sha256"] for r in rows if r["binary_sha256"]}) > 1:
        raise ValueError("Mixed native solver builds")
    write("trials.csv", rows)
    with (ROOT.parent / "data/xla_reference.csv").open() as f:
        refs = {r["instance"]: r for r in csv.DictReader(f)}
    with (ROOT.parents[1] / "lower_bounds/bounds.csv").open() as f:
        bounds = {r["instance"]: r for r in csv.DictReader(f)}
    summaries = []
    for instance in INSTANCES:
        for arm, multiples in arms.items():
            group = [r for r in rows if r["instance"] == instance and r["arm"] == arm]
            for clock in ("solve_s", "elapsed_s"):
                for m in multiples:
                    summaries.append(summary(group, clock, m, refs[instance], bounds[instance]))
    write("comparison.csv", summaries)
    for arm in arms:
        print(arm, Counter(r["status"] for r in rows if r["arm"] == arm))


if __name__ == "__main__":
    main()

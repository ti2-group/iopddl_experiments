"""Audit the entire design, including failures, then score strict deadline views."""
import csv
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path
import re
from statistics import median

from run import ARMS, ROOT, OUTPUT, SEEDS, INSTANCES, budget, trial


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else {}


def write(name, rows):
    with (OUTPUT / name).open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def audit(arm, task, job, accounting):
    instance, seed = trial(task)
    folder = OUTPUT / "runs" / arm / instance / str(seed)
    result = read_json(folder / "result.json")
    info = result or read_json(folder / "process.json") or read_json(folder / "launch.json")
    state, host, resources = accounting.get(job, ("", "", ""))
    status = result.get("native", {}).get("status")
    parameters = info.get("parameters") or ""
    if not result:
        status = "UNSCORED"
    elif result["exit_code"] or not status:
        status = "PROCESS_ERROR"
    elif (info["seed"] != seed or info["instance"] != instance or info["arm"] != arm
          or not info["encoding_logged"] or info["limit_s"] != budget(instance) * max(ARMS[arm])
          or len(info["cpus"]) != 8 or not info["peak_rss_kib"]
          or not re.search(rf"\brandom_seed: {seed}\b", parameters)
          or "num_workers: 8" not in parameters or info["truncated"]):
        status = "CHECK_LOG"
    peak = info.get("peak_rss_kib")
    cgroup = info.get("cgroup_peak_bytes")
    row = dict(instance=instance, seed=seed, arm=arm, job=job, state=state,
               host=host or info.get("host"), resources=resources, status=status,
               budget_s=budget(instance), limit_s=budget(instance) * max(ARMS[arm]),
               setup_s=info.get("setup_s"), elapsed_s=info.get("elapsed_s"),
               callbacks=info.get("callbacks"), invalid=info.get("invalid"),
               peak_rss_gib=peak / 2**20 if peak else None,
               rss_over_32_gib=info.get("over_32_gib"),
               cgroup_peak_gib=cgroup / 2**30 if cgroup else None,
               cgroup_over_32_gib=cgroup > 32 * 2**30 if cgroup else None)
    for clock in ("solve_s", "elapsed_s"):
        for m in (1, 2):
            key = f"{clock}_{m}x"
            event = result.get("checkpoints", {}).get(key) or {}
            row[key + "_cost"] = event.get("cost")
            row[key + "_time"] = event.get(clock)
    return row


def summary(group, clock, multiple, ref):
    field = f"{clock}_{multiple}x_cost"
    costs = [r[field] for r in group if r[field] is not None]
    valid_runs = [r for r in group if r["status"] in
                  {"OPTIMAL", "FEASIBLE", "NO_SOLUTION_RETURNED"} and
                  r["state"] in {"", "COMPLETED"}]
    # Ten-seed median with absent incumbents valued at infinity.
    med = None
    if len(valid_runs) == len(SEEDS) and len(costs) >= 6:
        med = median(Decimal(c) for c in sorted(costs)[4:6])
    ref_cost = Decimal(ref["node_median"])
    return dict(instance=ref["instance"], arm=group[0]["arm"], clock=clock,
                multiple=multiple, deadline_s=int(ref["budget_s"]) * multiple,
                clean_trials=len(valid_runs), feasible=len(costs),
                node_median=ref_cost, archived_gurobi_1x=ref["gurobi_cost"],
                best=min(costs, default=None), median=med,
                median_over_node=float(med / ref_cost) if med is not None else None,
                within_one_percent=sum(100*c <= 101*ref_cost for c in costs),
                rss_measured=sum(r["peak_rss_gib"] is not None for r in group),
                rss_over_32_gib=sum(r["rss_over_32_gib"] is True for r in group),
                max_rss_gib=max((r["peak_rss_gib"] for r in group if r["peak_rss_gib"]), default=None))


def main():
    arrays = dict(line.split() for line in (OUTPUT / "arrays.txt").read_text().splitlines())
    accounting = {}
    if (OUTPUT / "accounting.txt").exists():
        for line in (OUTPUT / "accounting.txt").read_text().splitlines():
            job, state, host, resources = line.split("|")
            accounting[job] = state, host, resources
    rows = [audit(arm, i, f"{arrays[arm]}_{i}", accounting)
            for arm in ARMS for i in range(len(SEEDS) * len(INSTANCES))]
    write("trials.csv", rows)
    with (ROOT.parent / "data/xla_reference.csv").open() as f:
        refs = {r["instance"]: r for r in csv.DictReader(f)}
    summaries = []
    for instance in INSTANCES:
        for arm, multiples in ARMS.items():
            group = [r for r in rows if r["instance"] == instance and r["arm"] == arm]
            for clock in ("solve_s", "elapsed_s"):
                for m in multiples:
                    summaries.append(summary(group, clock, m, refs[instance]))
    write("comparison.csv", summaries)
    for arm in ARMS:
        print(arm, Counter(r["status"] for r in rows if r["arm"] == arm))
    print("Non-completed jobs", Counter(r["state"] for r in rows if r["state"] != "COMPLETED"))


if __name__ == "__main__":
    main()

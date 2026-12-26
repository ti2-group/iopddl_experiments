"""One hour from model loading through CP-SAT, with the best validated IOPDDL plan."""

import time

START = time.monotonic()

import argparse
import json
import os
import resource
import socket
from prepare import PAIRS, SEEDS, evaluate
from cp_sat import solve
from trial import WORK, save


def lower_bound(task, seconds, workers):
    pair = PAIRS[task % 4]
    variant = ("node", "both")[task // 4]
    key = f"{pair}-{variant}"
    folder = WORK / "bounds" / key
    folder.mkdir(parents=True, exist_ok=False)
    problem = json.loads((WORK / "inputs" / f"{key}.json").read_bytes())["problem"]
    inputs = WORK / "runs/iopddl" / pair / variant
    candidates = []
    for seed in SEEDS:
        result = json.loads((inputs / str(seed) / "result.json").read_text())
        if result["best"] is not None:
            candidates.append((result["best"], seed))
    if not candidates:
        raise ValueError(f"No feasible IOPDDL plan for {key}")
    cap, seed = min(candidates)
    hint = json.loads((inputs / str(seed) / "best.json").read_bytes())
    if evaluate(problem, hint) != cap:
        raise ArithmeticError("Invalid reduced-graph hint")
    result = dict(
        pair=pair,
        variant=variant,
        workers=workers,
        solver_seed=1,
        plan_seed=seed,
        initial_upper=cap,
        upper=cap,
        lower=0,
        best_s=None,
        seconds=seconds,
        job=os.getenv("SLURM_JOB_ID"),
        host=socket.gethostname(),
    )
    save(folder / "setup.json", result)

    def remaining():
        return seconds - (time.monotonic() - START)

    def emit(lower, source, sweep=0):
        elapsed = time.monotonic() - START
        if lower > result["upper"]:
            raise ArithmeticError("Dual exceeds feasible plan")
        if elapsed <= seconds and lower > result["lower"]:
            result.update(lower=lower, best_s=elapsed)
            with (folder / "bounds.jsonl").open("a") as stream:
                print(json.dumps(dict(seconds=elapsed, lower=lower, source=source)), file=stream)

    def check(p, plan):
        cost = evaluate(p, plan)
        if cost < result["lower"]:
            raise ArithmeticError("Solution contradicts lower bound")
        if cost < result["upper"] and remaining() >= 0:
            result["upper"] = cost
            save(folder / "best.json", plan)
        return cost

    params = dict(strategies=hint, cost=cap, workers=workers, solver_seed=1)
    status = solve(problem, params, remaining, emit, check)
    result.update(
        status=status,
        elapsed_s=time.monotonic() - START,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        closed=result["lower"] == result["upper"],
    )
    save(folder / "result.json", result)
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", type=int, choices=range(8))
    parser.add_argument("--seconds", type=int, default=3600)
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    lower_bound(args.task, args.seconds, args.workers)

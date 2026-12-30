"""Compute one S10 bound with the selected solver, including model setup."""

import time

START = time.monotonic()

import argparse
import json
import os
import resource
import socket
import sys
from prepare import CONFIG, PAIRS, PLANS, SEEDS, evaluate
import cp_sat
import pricing
from trial import WORK, save


def trial_hint(pair, variant):
    inputs = WORK / "runs/iopddl" / pair / variant
    candidates = []
    for seed in SEEDS:
        result = json.loads((inputs / str(seed) / "result.json").read_text())
        if result["best"] is not None:
            candidates.append((result["best"], seed))
    if not candidates:
        raise ValueError(f"No feasible IOPDDL plan for {pair}-{variant}")
    cap, seed = min(candidates)
    hint = json.loads((inputs / str(seed) / "best.json").read_bytes())
    return cap, seed, hint


def lower_bound(task, seconds, workers):
    pair = PAIRS[task % 4]
    variant = ("node", "both")[task // 4]
    key = f"{pair}-{variant}"
    folder = WORK / "bounds" / key
    folder.mkdir(parents=True, exist_ok=False)
    problem = json.loads((WORK / "inputs" / f"{key}.json").read_bytes())["problem"]
    solver = pricing.solver_for(pair, variant)
    if solver == "toulbar":
        cap, seed, hint = PLANS[key]["cost"], None, PLANS[key]["strategies"]
        solver_seed = CONFIG["instances"][pair[1]]["solver_seed"]
        workers = 1
    else:
        cap, seed, hint = trial_hint(pair, variant)
        solver_seed = 1
    if evaluate(problem, hint) != cap:
        raise ArithmeticError("Invalid reduced-graph hint")
    result = dict(
        pair=pair,
        variant=variant,
        solver=solver,
        workers=workers,
        solver_seed=solver_seed,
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
            print(json.dumps(dict(seconds=elapsed, lower=lower, source=source)), file=stream)

    def check(p, plan):
        cost = evaluate(p, plan)
        if cost < result["lower"]:
            raise ArithmeticError("Solution contradicts lower bound")
        if cost < result["upper"] and remaining() >= 0:
            result["upper"] = cost
            save(folder / "best.json", plan)
        return cost

    with (folder / "bounds.jsonl").open("w", buffering=1) as stream:
        if solver == "toulbar":
            status = pricing.solve(problem, pair, hint, solver_seed, remaining, emit)
        else:
            params = dict(strategies=hint, cost=cap, workers=workers, solver_seed=solver_seed)
            status = cp_sat.solve(problem, params, remaining, emit, check)
    if result["best_s"] is None:
        raise TimeoutError(f"No positive lower bound within {seconds}s for {key}")
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result.update(
        status=status,
        elapsed_s=time.monotonic() - START,
        peak_rss_kib=rss // 1024 if sys.platform == "darwin" else rss,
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

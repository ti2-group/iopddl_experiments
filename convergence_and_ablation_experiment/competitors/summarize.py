"""Write one row per competitor trial using the validated incumbent events."""
import argparse
import csv
import json
from pathlib import Path

from run import METHODS, SEEDS, INSTANCES, MOROZOV_PHASE_INSTANCES, OUTPUT


def trial_rows(trials):
    for phase in ("full", *MOROZOV_PHASE_INSTANCES):
        instances = MOROZOV_PHASE_INSTANCES.get(phase, INSTANCES)
        methods = METHODS if phase == "full" else ("morozov",)
        for method in methods:
            for instance in sorted(instances):
                for seed in SEEDS:
                    path = trials / phase / method / instance / f"seed-{seed}.json"
                    if not path.is_file():
                        continue
                    run = json.loads(path.read_text())
                    if (run["method"], run["instance"], run["seed"]) != (method, instance, seed):
                        raise ValueError(f"Trial identity mismatch in {path}")
                    events = sorted(run["events"])
                    within_budget = [(seconds, cost) for seconds, cost in events
                                     if 0 <= seconds <= run["budget"]]
                    best = min(within_budget, key=lambda event: (event[1], event[0]), default=None)
                    yield {
                        "phase": phase,
                        "method": method,
                        "instance": instance,
                        "seed_or_repeat": seed,
                        "seed_applied": method in ("morozov", "aoyama"),
                        "budget_s": run["budget"],
                        "clock": "process_wall",
                        "exit_code": run["exit_code"],
                        "elapsed_s": run["elapsed"],
                        "first_valid_s": within_budget[0][0] if within_budget else None,
                        "best_cost_at_budget": best[1] if best else None,
                        "best_cost_time_s": best[0] if best else None,
                        "returned_cost": run["final_cost"],
                        "validated_improvements": len(events),
                        "invalid_candidates": run["invalid_count"],
                        "mismatched_costs": run["mismatched_cost_count"],
                        "trial": path.relative_to(trials).as_posix(),
                    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=Path, default=OUTPUT)
    parser.add_argument("--out", type=Path, default=OUTPUT / "trials.csv")
    args = parser.parse_args()
    rows = list(trial_rows(args.trials))
    if not rows:
        parser.error(f"No trial JSON files under {args.trials}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

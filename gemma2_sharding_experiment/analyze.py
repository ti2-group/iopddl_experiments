#!/usr/bin/env python3
"""Write a CSV with a row for every planned solver cutoff and GPU replay."""
import argparse
import csv
import json
from pathlib import Path

from experiment import (MESHES, OUTPUT_TOKENS, PROMPT_LENGTHS, WORKLOADS, case_iter,
                        checkpoints, read, trial_dir, workload_dir)

FIELDS = (
    "workload", "devices", "mesh", "prompt_tokens", "output_tokens", "output_tokens_per_s",
    "crosscuts", "solver", "seed", "checkpoint", "cutoff_s",
    "solve_status", "solve_exit_code", "solve_host", "solve_job_id", "first_feasible_s", "score_published_s",
    "solve_elapsed_s", "objective_ns", "objective_s", "live_peak_bytes",
    "assignment_sha256", "replay_status", "replay_host", "replay_job_id", "scheduler", "compiled_peak_bytes",
    "compile_s", "gpu_median_s", "warmup_ns", "samples_ns", "loss",
    "gradient_norm", "updated_b_matrices", "artifacts",
)


def rows(run):
    for mesh, workload, arm, solver, seed in case_iter():
        trial = trial_dir(run, mesh, arm, solver, seed, workload)
        solve = read(trial / "solve.json") if (trial / "solve.json").is_file() else {}
        # Older solves did not record their budget. Keep their original cutoffs.
        cutoffs = solve.get("cutoffs_s") or checkpoints(workload, solver, mesh=None if solve else mesh)
        labels = [str(cutoff) for cutoff in cutoffs]
        if solver == "cp_sat":
            labels.append("returned")
        for label in labels:
            slot = trial / label
            plan = solve.get("plans", {}).get(label, {})
            replay = read(slot / "replay.json") if (slot / "replay.json").is_file() else {}
            row = {
                "workload": workload, "prompt_tokens": PROMPT_LENGTHS.get(workload),
                "output_tokens": OUTPUT_TOKENS if workload in PROMPT_LENGTHS else None,
                "devices": mesh, "mesh": "x".join(map(str, MESHES[mesh])),
                "crosscuts": arm, "solver": solver, "seed": seed, "checkpoint": label,
                "cutoff_s": int(label) if label.isdecimal() else None,
                "solve_status": solve.get("status", "pending"),
                "solve_exit_code": solve.get("exit_code"),
                "solve_host": solve.get("host"), "solve_job_id": solve.get("slurm_job_id"),
                "first_feasible_s": solve.get("first_feasible_s"),
                "solve_elapsed_s": solve.get("elapsed_seconds"),
                "score_published_s": plan.get("publication_s"),
                "objective_ns": plan.get("objective_ns"),
                "objective_s": plan["objective_ns"] / 1e9 if plan else None,
                "live_peak_bytes": plan.get("live_peak_bytes"),
                "assignment_sha256": plan.get("assignment_sha256"),
                "replay_status": replay.get("status", "pending" if plan or not solve else
                                            "incomplete" if solve.get("exit_code") else "no_plan"),
                "replay_host": replay.get("host"), "replay_job_id": replay.get("slurm_job_id"),
                "artifacts": str(slot.relative_to(run)),
            }
            row.update(replay_fields(slot, replay))
            yield row

    for workload in WORKLOADS["1"]:
        slot = workload_dir(run, "1", workload) / "baseline"
        replay = read(slot / "replay.json") if (slot / "replay.json").is_file() else {}
        yield {"workload": workload, "devices": "1", "mesh": "1",
               "prompt_tokens": PROMPT_LENGTHS[workload], "output_tokens": OUTPUT_TOKENS,
               "solver": "baseline", "replay_status": replay.get("status", "pending"),
               "replay_host": replay.get("host"), "artifacts": str(slot.relative_to(run)),
               **replay_fields(slot, replay)}


def replay_fields(slot, replay):
    if not replay:
        return {}
    attempt = replay["attempts"][-1]
    result = {"scheduler": attempt["scheduler"]}
    path = slot / attempt["path"]
    if (path / "memory.json").is_file():
        memory = read(path / "memory.json")
        result.update(compiled_peak_bytes=memory["compiled_peak_bytes"],
                      compile_s=memory["compile_ns"] / 1e9)
    if replay["status"] == "measured":
        timing = read(path / "timing.json")
        result.update(gpu_median_s=timing["median_ns"] / 1e9,
                      warmup_ns=json.dumps(timing["warmup_ns"]),
                      samples_ns=json.dumps(timing["samples_ns"]))
        if "metrics" in timing:
            result.update(loss=timing["metrics"][-1]["loss"],
                          gradient_norm=timing["metrics"][-1]["gradient_norm"],
                          updated_b_matrices=timing["updated_b_matrices"])
        else:
            result.update(output_tokens_per_s=timing["output_tokens_per_s"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results.csv"))
    args = parser.parse_args()
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, FIELDS)
        writer.writeheader()
        writer.writerows(rows(args.run))


if __name__ == "__main__":
    main()

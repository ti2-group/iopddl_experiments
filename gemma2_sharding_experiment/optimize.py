#!/usr/bin/env python3
"""Export a mesh on an Ara CPU and run one cold solver seed."""
import argparse
import hashlib
import os
from pathlib import Path
import socket

from experiment import (ARMS, MESHES, SEEDS, SOLVERS, WORKLOADS, checkpoints, configure_runtime,
                        optimizer_for, save, trial_dir, workload_dir)


def checkpoint_hash(path):
    return hashlib.sha256((path / "config.json").read_bytes()).hexdigest()


def prepare(args):
    configure_runtime(args.mesh)
    from gemma import workload_for

    workloads = WORKLOADS[args.mesh]
    for workload in (work for work in workloads if work in (args.workload or workloads)):
        work = workload_for(args.checkpoint, workload)
        for arm in ARMS:
            optimizer = optimizer_for(args.mesh, arm)
            base = workload_dir(args.run, args.mesh, workload) / arm
            base.mkdir(parents=True)
            print(f"Exporting {args.mesh}-GPU {workload} {arm}", flush=True)
            problem = optimizer.export(work.step, *work.abstract_inputs(),
                                       replicated_args=work.replicated_args)
            problem.save(base / "problem")
            work.save_batch(base / "batch.npz")
            save(base / "inputs.json", {"checkpoint_config": checkpoint_hash(args.checkpoint),
                                        "crosscut_count": len(problem.crosscuts)})


def solve(args):
    # This stage runs a host-only solver and never initializes CUDA.
    os.environ.update(JAX_PLATFORMS="cpu", OMP_NUM_THREADS="8", OPENBLAS_NUM_THREADS="1")
    from jax_iopddl import ShardingProblem

    base = workload_dir(args.run, args.mesh, args.workload) / args.arm
    problem = ShardingProblem.load(base / "problem")
    out = trial_dir(args.run, args.mesh, args.arm, args.solver, args.seed, args.workload)
    out.mkdir(parents=True)
    cutoffs = checkpoints(args.workload, args.solver, mesh=args.mesh)
    result = problem.solve(
        solver=args.solver,
        seed=args.seed, timeout=cutoffs[-1], workers=8, checkpoints=cutoffs,
        log_dir=out / "journal",
    )
    result.save(out / "result.json")
    plans = {str(c): plan for c, plan in result.checkpoints.items() if plan}
    if args.solver == "cp_sat" and result.returned:
        plans["returned"] = result.returned
    rows = {}
    for label, point in plans.items():
        slot = out / label
        slot.mkdir()
        assignment = slot / "assignment.json"
        point.assignment.save(assignment)
        rows[label] = {
            "objective_ns": point.assignment.objective,
            "live_peak_bytes": point.assignment.live_peak_bytes,
            "publication_s": point.published_at,
            "assignment_sha256": hashlib.sha256(assignment.read_bytes()).hexdigest(),
        }
    save(out / "solve.json", {
        "status": result.status, "exit_code": result.exit_code,
        "cutoffs_s": cutoffs,
        "elapsed_seconds": result.elapsed, "first_feasible_s": result.first_feasible,
        "proven_optimal": result.proven_optimal, "rejected_vectors": result.rejected_vectors,
        "host": socket.gethostname(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "plans": rows,
    })
    if result.exit_code or result.status == "interrupted":
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "solve"):
        sub = commands.add_parser(name)
        sub.add_argument("--mesh", choices=MESHES, required=True)
        sub.add_argument("--run", type=Path, required=True)
        if name == "prepare":
            sub.add_argument("--checkpoint", type=Path, required=True)
            sub.add_argument("--workload", choices=WORKLOADS["2"], action="append",
                             help="Export this workload. Repeat to select several (default: all on the mesh)")
        else:
            sub.add_argument("--workload", choices=WORKLOADS["2"], default="sft")
            sub.add_argument("--arm", choices=ARMS, required=True)
            sub.add_argument("--solver", choices=SOLVERS, required=True)
            sub.add_argument("--seed", type=int, choices=SEEDS, required=True)
    args = parser.parse_args()
    selected = args.workload if args.command == "prepare" else [args.workload]
    for workload in selected or ():
        if workload not in WORKLOADS[args.mesh]:
            parser.error(f"{workload} is unavailable on mesh {args.mesh}")
    args.run = args.run.resolve()
    {"prepare": prepare, "solve": solve}[args.command](args)


if __name__ == "__main__":
    main()

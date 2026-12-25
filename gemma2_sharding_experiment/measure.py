#!/usr/bin/env python3
"""Fetch and replay saved plans on the matching GPU mesh."""
import argparse
from contextlib import contextmanager, nullcontext
import fcntl
import hashlib
import math
import os
from pathlib import Path
import statistics
import socket
import subprocess
import sys
import tempfile
import time

from experiment import (ARMS, CHECKPOINTS, GPU_BUDGETS, MESHES, SEEDS, SOLVERS,
                        case_iter, configure_runtime, optimizer_for, read, save, trial_dir)
from optimize import checkpoint_hash


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

MEMORY_ERRORS = ("compiled peak", "memoryerror: compiled", "out of memory",
                 "out_of_memory", "resource_exhausted")


def gpu_step(args):
    settings = configure_runtime(args.mesh, replay=True, scheduler=args.scheduler)
    import numpy as np
    from gemma import Workload
    from jax_iopddl import Assignment

    args.output.mkdir()
    save(args.output / "runtime.json", settings)
    import jax

    work = Workload(args.checkpoint)
    batch_path = args.output / "batch.npz"
    np.savez(batch_path, tokens=work.batch[0], targets=work.batch[1], mask=work.batch[2])
    if sha(batch_path) != sha(args.batch):
        raise RuntimeError("The measurement batch differs from the solver export")
    assignment = Assignment.load(args.assignment)
    optimizer = optimizer_for(args.mesh)
    cap = GPU_BUDGETS[args.mesh]
    plan = optimizer.replay(work.step, *work.abstract_inputs(), assignment=assignment,
                            compiled_memory_budget=cap, replicated_args=(2,))
    executable = plan.executable
    mem = executable.memory_analysis()
    save(args.output / "memory.json", {
        "arguments_bytes": mem.argument_size_in_bytes, "outputs_bytes": mem.output_size_in_bytes,
        "temporaries_bytes": mem.temp_size_in_bytes, "aliases_bytes": mem.alias_size_in_bytes,
        "compiled_peak_bytes": plan.compiled_memory, "compiled_cap_bytes": cap,
        "compile_ns": round(plan.compile_time * 1e9),
    })
    inputs = jax.block_until_ready(work.inputs(executable))
    times, metrics = [], []
    for _ in range(7):
        state = None  # Release the previous unrolled output before timing.
        start = time.perf_counter_ns()
        state, (loss, norm) = jax.block_until_ready(executable(*inputs))
        times.append(time.perf_counter_ns() - start)
        loss, norm = float(loss), float(norm)
        if not math.isfinite(loss) or not math.isfinite(norm) or norm <= 0:
            raise RuntimeError("Invalid training loss or gradient norm")
        metrics.append({"loss": loss, "gradient_norm": norm})
    updated, _, _, step = state
    changed = sum(bool(jax.device_get(jax.numpy.any(b != 0))) for _, b in updated.values())
    if int(step) != 1 or changed != 322:
        raise RuntimeError(f"Optimizer validation failed for {changed} adapter B matrices")
    save(args.output / "timing.json", {
        "scheduler": args.scheduler, "warmup_ns": times[:2], "samples_ns": times[2:],
        "median_ns": statistics.median(times[2:]), "metrics": metrics,
        "updated_b_matrices": changed, "devices": [str(d) for d in optimizer.jax_mesh.devices.flat],
    })


def measure_case(args):
    trial = trial_dir(args.run, args.mesh, args.arm, args.solver, args.seed)
    if not (trial / "solve.json").is_file():
        print(f"Missing solve results for {trial}", file=sys.stderr)
        return False
    solve = read(trial / "solve.json")
    if not solve["plans"]:
        print(f"No verified plan to replay for {trial}")
        return True
    labels = [str(cutoff) for cutoff in CHECKPOINTS[args.solver]]
    if args.solver == "cp_sat":
        labels.append("returned")
    base = args.run / args.mesh / args.arm
    if checkpoint_hash(args.checkpoint) != read(base / "inputs.json")["checkpoint_config"]:
        raise ValueError("The replay checkpoint configuration differs from export")
    failed = False
    for label in labels:
        if label not in solve["plans"]:
            continue
        slot = trial / label
        saved = slot / "assignment.json"
        if sha(saved) != solve["plans"][label]["assignment_sha256"]:
            raise ValueError("Assignment differs from its solve record")
        if (slot / "replay.json").is_file() and read(slot / "replay.json")["status"] == "measured":
            continue
        attempt_root = slot / f"replay-{os.environ.get('SLURM_JOB_ID', os.getpid())}"
        attempt_root.mkdir()
        hardware = ["nvidia-smi", "--query-gpu=index,name,uuid,pci.bus_id,driver_version", "--format=csv"]
        (attempt_root / "hardware.csv").write_bytes(subprocess.check_output(hardware))
        (attempt_root / "topology.txt").write_bytes(subprocess.check_output(["nvidia-smi", "topo", "-m"]))
        attempts = []
        for scheduler in ("default", "lhs"):
            output = attempt_root / scheduler
            cmd = [sys.executable, __file__, "--step", "--mesh", args.mesh,
                   "--checkpoint", str(args.checkpoint), "--output", str(output),
                   "--scheduler", scheduler, "--batch", str(base / "batch.npz"), "--assignment", str(saved)]
            log = attempt_root / (scheduler + ".log")
            with log.open("wb") as stream:
                result = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT)
            memory_failed = result.returncode and any(
                phrase in log.read_text(errors="replace").lower() for phrase in MEMORY_ERRORS
            )
            attempts.append({"scheduler": scheduler, "exit_code": result.returncode,
                             "memory_failure": bool(memory_failed), "path": str(output.relative_to(slot))})
            if result.returncode == 0 or not memory_failed:
                break
        status = "measured" if result.returncode == 0 else "memory_failure" if memory_failed else "failed"
        save(slot / "replay.json", {"status": status, "attempts": attempts,
                                     "host": socket.gethostname(), "slurm_job_id": os.environ.get("SLURM_JOB_ID")})
        if result.returncode:
            failed = True
    return not failed


def fetch_replays(source, run, mesh):
    """Copy the measured batch, solve summaries and portable assignments."""
    destination = run / mesh
    destination.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        "rsync", "-a", "--protect-args", "--prune-empty-dirs",
        "--exclude=problem/", "--exclude=journal/", "--exclude=replay-*/",
        "--include=*/", "--include=inputs.json", "--include=batch.npz",
        "--include=solve.json", "--include=assignment.json", "--exclude=*",
        "--", f"{source.rstrip('/')}/{mesh}/", f"{destination}/",
    ], check=True)


@contextmanager
def local_gpu_lock():
    """Serialize local experiment replays across result directories."""
    lock = Path(tempfile.gettempdir()) / f"gemma2-replay-{os.getuid()}.lock"
    with lock.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another local Gemma replay is running") from error
        yield


def measure(args):
    if args.from_run:
        fetch_replays(args.from_run, args.run, args.mesh)
    selection = (args.arm, args.solver, args.seed)
    cases = ([selection] if all(selection) else
             [(arm, solver, seed) for mesh, arm, solver, seed in case_iter() if mesh == args.mesh])
    local = not os.environ.get("SLURM_JOB_ID")
    failed = False
    with local_gpu_lock() if local else nullcontext():
        for arm, solver, seed in cases:
            if local:
                active = subprocess.check_output(
                    ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                    text=True,
                )
                if active.strip():
                    raise RuntimeError("The local GPUs already have active compute processes")
            case = argparse.Namespace(**(vars(args) | {"arm": arm, "solver": solver, "seed": seed}))
            if not measure_case(case):
                failed = True
    if failed:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", choices=MESHES, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--from-run", help="Copy replay inputs from HOST:/path/to/run")
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--solver", choices=SOLVERS)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--step", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--batch", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--assignment", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--scheduler", choices=("default", "lhs"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.resolve())
    if args.step:
        gpu_step(args)
    elif args.run is None:
        parser.error("--run is required")
    elif any((args.arm, args.solver, args.seed)) and not all((args.arm, args.solver, args.seed)):
        parser.error("Supply --arm, --solver, and --seed together for a single replay")
    else:
        measure(args)


if __name__ == "__main__":
    main()

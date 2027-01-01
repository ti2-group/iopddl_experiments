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

from experiment import (ARMS, GPU_BUDGETS, MESHES, OUTPUT_TOKENS, SEEDS, SOLVERS, WORKLOADS,
                        case_iter, checkpoints, configure_runtime, optimizer_for, read,
                        save, trial_dir, workload_dir)
from optimize import checkpoint_hash
from verify_alice import references


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

MEMORY_ERRORS = ("compiled peak", "memoryerror: compiled", "out of memory",
                 "out_of_memory", "resource_exhausted")


def time_workload(work, executable, workload):
    """Time synchronized requests with placement and validation outside the timer."""
    import jax
    import numpy as np

    training = workload == "sft"
    warmups = 2 if training else 3
    inputs = jax.block_until_ready(work.inputs(executable))
    times, metrics = [], []
    generated = None
    for _ in range(warmups + 5):
        result = state = None  # Release the previous output before timing.
        start = time.perf_counter_ns()
        result = jax.block_until_ready(executable(*inputs))
        times.append(time.perf_counter_ns() - start)
        if training:
            state, (loss, norm) = result
            loss, norm = float(loss), float(norm)
            if not math.isfinite(loss) or not math.isfinite(norm) or norm <= 0:
                raise RuntimeError("Invalid training loss or gradient norm")
            metrics.append({"loss": loss, "gradient_norm": norm})
        else:
            tokens = np.asarray(jax.device_get(result))
            if (tokens.shape != (1, OUTPUT_TOKENS) or not np.issubdtype(tokens.dtype, np.integer)
                    or np.any(tokens < 0) or np.any(tokens >= work.vocab_size)):
                raise RuntimeError("Invalid generated tokens")
            if generated is not None and not np.array_equal(tokens, generated):
                raise RuntimeError("The same executable generated different tokens on repeat requests")
            generated = tokens
    samples = times[warmups:]
    median = statistics.median(samples)
    timing = {"warmup_ns": times[:warmups], "samples_ns": samples, "median_ns": median}
    if training:
        updated, _, _, step = state
        changed = sum(bool(jax.device_get(jax.numpy.any(b != 0))) for _, b in updated.values())
        if int(step) != 1 or changed != 322:
            raise RuntimeError(f"Optimizer validation failed for {changed} adapter B matrices")
        timing.update(metrics=metrics, updated_b_matrices=changed)
    else:
        reference = references()[workload]["generated_ids"]
        matches = [a == b for a, b in zip(generated[0].tolist(), reference, strict=True)]
        timing.update(prompt_tokens=work.prompt.shape[1], output_tokens=generated.size,
                      a6000_matching_positions=sum(matches),
                      a6000_first_mismatch=next((i for i, equal in enumerate(matches, 1)
                                                 if not equal), None),
                      output_tokens_per_s=generated.size * 1e9 / median,
                      generated_ids=generated[0].tolist())
    return timing


def gpu_step(args):
    settings = configure_runtime(args.mesh, replay=True)
    import jax
    from gemma import workload_for

    args.output.mkdir()
    save(args.output / "runtime.json", settings)
    work = workload_for(args.checkpoint, args.workload)
    batch_path = args.output / "batch.npz"
    work.save_batch(batch_path)
    cap = GPU_BUDGETS[args.mesh]
    if args.mesh == "1":
        devices = jax.local_devices(backend="gpu")
        if len(devices) != 1 or "A6000" not in devices[0].device_kind:
            raise RuntimeError("The baseline needs exactly one visible RTX A6000")
        start = time.perf_counter_ns()
        with jax.default_device(devices[0]):
            executable = jax.jit(work.step).lower(*work.abstract_inputs()).compile()
        compile_ns = time.perf_counter_ns() - start
    else:
        from jax_iopddl import Assignment

        if sha(batch_path) != sha(args.batch):
            raise RuntimeError("The measurement batch differs from the solver export")
        assignment = Assignment.load(args.assignment)
        optimizer = optimizer_for(args.mesh, workload=args.workload)
        plan = optimizer.replay(work.step, *work.abstract_inputs(), assignment=assignment,
                                compiled_memory_budget=cap, replicated_args=work.replicated_args)
        executable = plan.executable
        compile_ns = round(plan.compile_time * 1e9)
        devices = optimizer.jax_mesh.devices.flat
    mem = executable.memory_analysis()
    peak = (mem.argument_size_in_bytes + mem.temp_size_in_bytes
            + max(0, mem.output_size_in_bytes - mem.alias_size_in_bytes))
    save(args.output / "memory.json", {
        "arguments_bytes": mem.argument_size_in_bytes, "outputs_bytes": mem.output_size_in_bytes,
        "temporaries_bytes": mem.temp_size_in_bytes, "aliases_bytes": mem.alias_size_in_bytes,
        "compiled_peak_bytes": peak, "compiled_cap_bytes": cap, "compile_ns": compile_ns,
    })
    if peak > cap:
        raise MemoryError(f"compiled peak {peak} exceeds budget {cap}")
    timing = time_workload(work, executable, args.workload)
    save(args.output / "timing.json", timing | {
        "scheduler": "default", "devices": [str(d) for d in devices],
    })


def measure_slot(args, slot, *, batch=None, assignment=None):
    if (slot / "replay.json").is_file() and read(slot / "replay.json")["status"] == "measured":
        return True
    attempt_root = Path(tempfile.mkdtemp(
        prefix=f"replay-{os.environ.get('SLURM_JOB_ID', os.getpid())}-", dir=slot,
    ))
    hardware = ["nvidia-smi", "--query-gpu=index,name,uuid,pci.bus_id,driver_version", "--format=csv"]
    (attempt_root / "hardware.csv").write_bytes(subprocess.check_output(hardware))
    (attempt_root / "topology.txt").write_bytes(subprocess.check_output(["nvidia-smi", "topo", "-m"]))
    output = attempt_root / "default"
    cmd = [sys.executable, __file__, "--step", "--mesh", args.mesh,
           "--workload", args.workload, "--checkpoint", str(args.checkpoint),
           "--output", str(output)]
    if assignment is not None:
        cmd.extend(["--batch", str(batch), "--assignment", str(assignment)])
    log = attempt_root / "default.log"
    with log.open("wb") as stream:
        result = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT)
    memory_failed = False
    if result.returncode:
        message = log.read_text(errors="replace").lower()
        memory_failed = any(phrase in message for phrase in MEMORY_ERRORS)
    status = "measured" if result.returncode == 0 else "memory_failure" if memory_failed else "failed"
    attempt = {"scheduler": "default", "exit_code": result.returncode,
               "memory_failure": memory_failed, "path": str(output.relative_to(slot))}
    save(slot / "replay.json", {"status": status, "attempts": [attempt],
                                "host": socket.gethostname(), "slurm_job_id": os.environ.get("SLURM_JOB_ID")})
    return result.returncode == 0


def measure_case(args):
    if args.mesh == "1":
        slot = workload_dir(args.run, "1", args.workload) / "baseline"
        slot.mkdir(parents=True, exist_ok=True)
        return measure_slot(args, slot)
    trial = trial_dir(args.run, args.mesh, args.arm, args.solver, args.seed, args.workload)
    if not (trial / "solve.json").is_file():
        print(f"Missing solve results for {trial}", file=sys.stderr)
        return False
    solve = read(trial / "solve.json")
    if not solve["plans"]:
        print(f"No verified plan to replay for {trial}")
        return True
    base = workload_dir(args.run, args.mesh, args.workload) / args.arm
    inputs = read(base / "inputs.json")
    if args.workload != "sft":
        prompt_hash = references()[args.workload]["prompt_fixture_sha256"]
        if inputs.get("prompt_sha256") != prompt_hash:
            raise ValueError("The replay prompt differs from export")
    if checkpoint_hash(args.checkpoint) != inputs["checkpoint_config"]:
        raise ValueError("The replay checkpoint configuration differs from export")
    ok = True
    for label, record in solve["plans"].items():
        slot = trial / label
        assignment = slot / "assignment.json"
        if sha(assignment) != record["assignment_sha256"]:
            raise ValueError("Assignment differs from its solve record")
        if not measure_slot(args, slot, batch=base / "batch.npz", assignment=assignment):
            ok = False
    return ok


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
    if args.mesh == "1":
        cases = [(workload, None, None, None) for workload in WORKLOADS["1"]
                 if args.workload in (None, workload)]
    elif args.seed is not None:
        cases = [(args.workload or "sft", args.arm, args.solver, args.seed)]
    else:
        cases = [case[1:] for case in case_iter()
                 if case.mesh == args.mesh and args.workload in (None, case.workload)]
    local = not os.environ.get("SLURM_JOB_ID")
    failed = False
    with local_gpu_lock() if local else nullcontext():
        for workload, arm, solver, seed in cases:
            if local:
                active = subprocess.check_output(
                    ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                    text=True,
                )
                if active.strip():
                    raise RuntimeError("The local GPUs already have active compute processes")
            case = argparse.Namespace(**(vars(args) | {"workload": workload, "arm": arm, "solver": solver, "seed": seed}))
            if not measure_case(case):
                failed = True
    if failed:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", choices=("1", *MESHES), required=True)
    parser.add_argument("--workload", choices=WORKLOADS["8"])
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
    args = parser.parse_args()
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.resolve())
    if args.run is None and not args.step:
        parser.error("--run is required")
    if args.workload is not None and args.workload not in WORKLOADS[args.mesh]:
        parser.error(f"{args.workload} is unavailable on mesh {args.mesh}")
    if args.mesh == "1" and any((args.from_run, args.arm, args.solver, args.seed)):
        parser.error("The one-GPU inference baseline has no solve, seed, or remote plan")
    if any((args.arm, args.solver, args.seed)) and not all((args.arm, args.solver, args.seed)):
        parser.error("Supply --arm, --solver, and --seed together for a single replay")
    if args.step:
        gpu_step(args)
    else:
        measure(args)


if __name__ == "__main__":
    main()

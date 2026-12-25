#!/usr/bin/env python3
"""Replay one saved plan on the matching GPU mesh without running a solver."""
import argparse
import math
import os
from pathlib import Path
import statistics
import socket
import subprocess
import sys
import time

from experiment import (ARMS, CHECKPOINTS, GPU_BUDGETS, MESHES, SEEDS, SOLVERS,
                        cuda_setup, mesh_for, read, save, sha, trial_dir, validate)
from optimize import hook_file

EXPECTED_GPUS = {"2": "A6000", "4": "V100-SXM2-16GB", "8": "V100-SXM2-16GB"}
MEMORY_ERRORS = ("compiled peak", "out of memory", "out_of_memory", "resource_exhausted")


def gpu_step(args, graph, saved, links):
    import numpy as np
    from gemma import Workload

    args.output.mkdir()
    dump = args.output / "compiler"
    dump.mkdir()
    os.environ["JAX_PLATFORMS"] = "cuda"
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "true"
    os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "bfc"
    if args.scheduler == "lhs":
        os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_gpu_enable_latency_hiding_scheduler=true"
    cuda_setup(args.mesh, dump, hook_file(dump, graph, saved), links)
    import jax

    mesh = mesh_for(args.mesh)
    if any(EXPECTED_GPUS[args.mesh] not in d.device_kind for d in mesh.devices.flat):
        raise RuntimeError(f"GPU model mismatch for mesh {args.mesh}: {mesh.devices}")
    work = Workload(args.checkpoint)
    batch_path = args.output / "batch.npz"
    np.savez(batch_path, tokens=work.batch[0], targets=work.batch[1], mask=work.batch[2])
    expected_batch = graph.parent / "batch.npz"
    if sha(batch_path) != sha(expected_batch):
        raise RuntimeError("The measurement batch differs from the solver export")
    start = time.perf_counter_ns()
    executable = work.compile(mesh)
    compilation = time.perf_counter_ns() - start
    mem = executable.memory_analysis()
    peak = mem.argument_size_in_bytes + mem.output_size_in_bytes + mem.temp_size_in_bytes - mem.alias_size_in_bytes
    cap = GPU_BUDGETS[args.mesh]
    save(args.output / "memory.json", {
        "arguments_bytes": mem.argument_size_in_bytes, "outputs_bytes": mem.output_size_in_bytes,
        "temporaries_bytes": mem.temp_size_in_bytes, "aliases_bytes": mem.alias_size_in_bytes,
        "compiled_peak_bytes": peak, "compiled_cap_bytes": cap, "compile_ns": compilation,
    })
    if peak > cap:
        raise MemoryError(f"compiled peak {peak} exceeds budget {cap}")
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
        "updated_b_matrices": changed, "devices": [str(d) for d in mesh.devices.flat],
    })


def measure_case(args):
    trial = trial_dir(args.run, args.mesh, args.arm, args.solver, args.seed)
    if not (trial / "solve.json").is_file():
        raise FileNotFoundError(f"Missing solve results for {trial}")
    solve = read(trial / "solve.json")
    if not solve["plans"]:
        print(f"No verified plan to replay for {trial}")
        return
    labels = [str(cutoff) for cutoff in CHECKPOINTS[args.solver]]
    if args.solver == "request":
        labels.append("returned")
    base = args.run / args.mesh / args.arm
    graph = base / "wheel/graph.json"
    manifest = read(base / "inputs.json")
    assert sha(graph) == manifest["graph"]
    assert sha(args.checkpoint / "config.json") == manifest["checkpoint_config"]
    links = base / "exact.links" if args.arm == "exact" else None
    if links:
        assert sha(links) == manifest["links"]
    problem = read(graph)["problem"]
    failed = False
    for label in labels:
        if label not in solve["plans"]:
            continue
        slot = trial / label
        saved = slot / "solution.json"
        solution = read(saved)
        assert sha(saved) == solve["plans"][label]["assignment_sha256"]
        assert validate(problem, solution["strategies"]) == (int(solution["objective"]), solution["max_usage"])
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
                   "--scheduler", scheduler, "--graph", str(graph), "--solution", str(saved)]
            if links:
                cmd.extend(["--links", str(links)])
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
    if failed:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", choices=MESHES, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--solver", choices=SOLVERS)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--step", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--graph", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--solution", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--links", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--scheduler", choices=("default", "lhs"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.resolve())
    if args.step:
        gpu_step(args, args.graph, args.solution, args.links)
    elif not all((args.run, args.arm, args.solver, args.seed)):
        parser.error("--run, --arm, --solver, and --seed are required")
    else:
        measure_case(args)


if __name__ == "__main__":
    main()

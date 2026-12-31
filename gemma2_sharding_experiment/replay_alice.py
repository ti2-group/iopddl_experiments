#!/usr/bin/env python3
"""Compile with a strict Volta cache, tune missing layouts, or measure saved executables."""

import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import statistics
import sys
import time

from experiment import (BUDGETS, HERE, MESHES, PILOT_SEEDS, SOLVERS,
                        WORKLOADS, case_iter, checkpoints, configure_runtime, price_path,
                        read, save, trial_dir, workload_dir)
from verify_alice import references


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def merge_cache(paths, target):
    """Merge pinned XLA textproto v3 records, with the most specific cache last."""
    records = {}
    for path in paths:
        header, *blocks = re.split(r"(?m)^results \{\n", path.read_text())
        if header.strip() != "version: 3":
            raise ValueError(f"{path} has an unexpected XLA cache format")
        for record in blocks:
            key, delimiter, _ = record.partition("  result {")
            if (not delimiter or not record.rstrip().endswith("}")
                    or '  device: "CUDA: 7.0' not in key or "  hlo: " not in key):
                raise ValueError(f"{path} has an incomplete or non-Volta cache record")
            records[key] = record
    if not records:
        raise ValueError("No compatible CUDA autotuning records")
    target.write_text("version: 3\n" + "".join("results {\n" + r for r in records.values()))
    return {"entries": len(records), "cache_sha256": sha(target),
            "source_sha256": [sha(path) for path in paths]}


def compile_flags(args, *, replay=False):
    # The CPU compiler and loaded V100 executable both use the established GPU policy.
    if os.environ.get("XLA_FLAGS"):
        raise ValueError("Clear XLA_FLAGS to use the recorded V100 compiler settings")
    nccl = {k: v for k, v in os.environ.items() if k.startswith("NCCL_")}
    configure_runtime(args.mesh, replay=True)
    os.environ.update(nccl, OMP_NUM_THREADS="1", JAX_ENABLE_COMPILATION_CACHE="false")
    if not replay:
        os.environ.update(JAX_PLATFORMS="cpu", CUDA_VISIBLE_DEVICES="")
    elif (os.environ["XLA_CLIENT_MEM_FRACTION"] != "0.90"
          or os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] != "true"):
        raise RuntimeError("The V100 benchmark requires 90% GPU preallocation")


def add_flags(*flags):
    os.environ["XLA_FLAGS"] = " ".join((os.environ.get("XLA_FLAGS", ""), *flags))


def prepare(args):
    trial = trial_dir(args.run, args.mesh, "exact", args.solver, args.seed, args.workload)
    slot = trial / str(args.cutoff)
    base = workload_dir(args.run, args.mesh, args.workload) / "exact"
    manifest = read(base / "problem/manifest.json")
    inputs = read(base / "inputs.json")
    log = read(trial / "solve.json")["plans"][str(args.cutoff)]
    plan = slot / "assignment.json"
    layout = read(plan)
    model = price_path(args.mesh, args.workload)
    fixture = references().get(args.workload, {})
    prompt_hash = fixture.get("prompt_fixture_sha256")
    model_hash = sha(model)
    config_hash = sha(args.checkpoint / "config.json")
    device_ids = list(range(int(args.mesh)))
    offset = inputs["normalization_ns"]
    source_hash = sha(HERE / "gemma.py")
    wheel_hash = sha(Path(sys.prefix) / "alice-wheel-sha256.txt")
    if (sha(plan) != log["assignment_sha256"]
            or layout["graph_sha256"] != manifest["graph_sha256"]
            or tuple(layout["mesh"]) != MESHES[args.mesh]
            or layout["crosscuts"] != manifest["crosscuts"]
            or layout["objective_offset"] != offset or offset != manifest["objective_offset"]
            or layout["objective"] != log["raw_objective_ns"]
            or layout["objective"] - offset != log["objective_ns"]
            or layout["live_peak_bytes"] > BUDGETS[args.mesh]
            or model_hash != inputs["cost_model_sha256"]
            or config_hash != inputs["checkpoint_config"]
            or prompt_hash != inputs["prompt_sha256"]
            or source_hash != inputs["gemma_source_sha256"]
            or wheel_hash != inputs["wheel_manifest_sha256"]
            or read(model)["target"]["device_ids"] != device_ids):
        raise ValueError("Replay input does not match the solver record")
    identity = {
        "workload": args.workload, "mesh": list(MESHES[args.mesh]),
        "plan_sha256": log["assignment_sha256"], "graph_sha256": layout["graph_sha256"],
        "raw_objective_ns": layout["objective"], "normalization_ns": offset,
        "objective_ns": log["objective_ns"], "prompt_sha256": prompt_hash,
        "checkpoint_config_sha256": config_hash, "model_sha256": model_hash,
        "gemma_source_sha256": source_hash, "wheel_manifest_sha256": wheel_hash,
        "scheduler": "default",
    }
    return slot / "portable", plan, model, identity


def make_work(args, plan, model, devices=None):
    from gemma import workload_for
    from jax_iopddl import Assignment, CostModel, Optimizer

    calibration = CostModel.load(model)
    if devices is None:
        devices = calibration.target.offline_devices()
    optimizer = Optimizer(cost_model=calibration, refine="never",
                          memory_budget=BUDGETS[args.mesh])
    optimizer._live_mesh = optimizer._mesh(devices)
    work = workload_for(args.checkpoint, args.workload)
    assignment = Assignment.load(plan)
    return optimizer, work, assignment, calibration.target.allocator_bytes


def run_assignment(optimizer, work, assignment, args, *, tuning=False):
    # Tuning saves compiler decisions only. CPU compilation records the replay cap.
    return optimizer.replay(work.step, *work.abstract_inputs(), assignment=assignment,
                            compiled_memory_budget=sys.maxsize if tuning else BUDGETS[args.mesh],
                            replicated_args=work.replicated_args)


def compile_on_cpu(args, target, plan, model, identity):
    compiled = target / "compiled"
    compiled.mkdir(exist_ok=True, parents=True)
    result = compiled / "result.json"
    executable = compiled / "exe"
    if result.exists():
        previous = read(result)
        if previous["status"] == "ok":
            if previous["identity"] != identity or previous["executable_sha256"] != sha(executable):
                raise ValueError("Existing offline executable has incompatible inputs")
            return
    cache = compiled / "cache.textproto"
    data = {"identity": identity}
    try:
        paths = list(args.cache or ())
        tuned = target / "tune" / "tuning-0.textproto"
        tune_record = tuned.with_name("rank-0.json")
        if tuned.exists():
            tuning = read(tune_record)
            if tuning["identity"] != identity or tuning["cache_sha256"] != sha(tuned):
                raise ValueError("Autotuning record does not match the saved plan and digest")
            paths.append(tuned)
        if not paths:
            save(result, {**data, "status": "cache_miss"})
            raise SystemExit("Autotuning cache unavailable. Run the tune subcommand on the GPUs.")
        data.update(merge_cache(paths, cache))
        add_flags(f'--xla_gpu_load_autotune_results_from="{cache}"',
                  "--xla_gpu_require_complete_aot_autotune_results=true")
        from jax_iopddl import _compiler
        from jax._src.lib import _jax

        optimizer, work, assignment, allocator = make_work(args, plan, model)

        class Captured(Exception):
            pass

        def capture(request, backend, module, devices, options, callbacks):
            if callbacks:
                raise ValueError("Host callbacks are unavailable in the offline executable")
            os.environ.update(json.loads(request))
            options = _compiler._allocator_options(options, allocator)
            start = time.monotonic()
            exe = backend.compile(module, executable_devices=_jax.DeviceList(tuple(devices)),
                                  compile_options=options)
            stats = exe.get_compiled_memory_stats()
            mem = {key: getattr(stats, key + "_size_in_bytes")
                   for key in ("argument", "temp", "output", "alias")}
            peak = mem["argument"] + mem["temp"] + max(0, mem["output"] - mem["alias"])
            data.update(compile_s=time.monotonic() - start, memory=mem, compiled_bytes=peak)
            if peak > BUDGETS[args.mesh]:
                data["status"] = "memory_failure"
            else:
                temporary = executable.with_suffix(".tmp")
                temporary.write_bytes(exe.serialize())
                temporary.replace(executable)
                data.update(status="ok", executable_sha256=sha(executable))
                (compiled / "final.hlo").write_text(exe.hlo_modules()[0].to_string())
            raise Captured

        _compiler.compile_isolated = capture
        try:
            run_assignment(optimizer, work, assignment, args)
        except Captured:
            save(result, data)
            if data["status"] != "ok":
                raise SystemExit(f"Compiled peak {data['compiled_bytes']} exceeds the 14 GiB cap")
            return
        raise RuntimeError("JAX did not invoke the compile-only backend")
    except Exception as error:
        status = "cache_miss" if "No cached config found" in str(error) else "failed"
        save(result, {**data, "status": status, "error": str(error)})
        raise


def initialize(jax, args):
    rank = int(os.environ["SLURM_PROCID"])
    count = int(args.mesh)
    host_index = int(os.environ["SLURM_NODEID"])
    local_rank = int(os.environ["SLURM_LOCALID"])
    if (int(os.environ["SLURM_NTASKS"]) != count or rank != host_index * 4 + local_rank
            or not 0 <= local_rank < 4
            or len(os.environ["CUDA_VISIBLE_DEVICES"].split(",")) != 1
            or os.environ.get("MPI_LOCALRANKID") != str(local_rank)):
        raise ValueError("Use four ranks per host with block placement and one visible GPU per rank")
    jax.distributed.initialize(coordinator_address=os.environ["ALICE_COORDINATOR_ADDRESS"],
                               num_processes=count, process_id=rank, local_device_ids=[0],
                               initialization_timeout=180)
    devices = sorted(jax.devices("gpu"), key=lambda d: d.process_index)
    if (len(jax.local_devices(backend="gpu")) != 1
            or [d.process_index for d in devices] != list(range(count))
            or [d.id for d in devices] != list(range(count))
            or any("V100" not in d.device_kind for d in devices)):
        raise RuntimeError(f"Unexpected V100 mesh {devices}")
    return rank, devices


def gpu_run(args, target, plan_path, model, identity):
    from jax_iopddl import _compiler

    import jax
    from jax.experimental import multihost_utils

    rank, devices = initialize(jax, args)
    try:
        optimizer, work, assignment, allocator = make_work(args, plan_path, model, devices)
        dest = target / args.command
        dest.mkdir(exist_ok=True, parents=True)
        if args.command == "tune":
            # Autotuning flags are installed before GPU backend initialization in main().
            from jax._src.interpreters import mlir

            def tune(request, backend, module, devices, options, callbacks):
                if callbacks:
                    raise ValueError("Unexpected host callbacks")
                os.environ.update(json.loads(request))
                options = _compiler._allocator_options(options, allocator)
                return backend.compile_and_load(mlir.module_to_bytecode(module), list(devices), options)

            _compiler.compile_isolated = tune
            plan = run_assignment(optimizer, work, assignment, args, tuning=True)
            cache = dest / f"tuning-{rank}.textproto"
            if not cache.is_file() or cache.stat().st_size < 100:
                raise RuntimeError("XLA did not emit a complete autotuning record")
            save(dest / f"rank-{rank}.json", {"identity": identity, "cache_sha256": sha(cache),
                                             "compiled_bytes": plan.compiled_memory})
            multihost_utils.sync_global_devices("alice-tune-done")
            return

        from distributed_measure import measure

        compiled = target / "compiled"
        binary = compiled / "exe"
        build = read(compiled / "result.json")
        if (build["status"] != "ok" or build["identity"] != identity
                or build["executable_sha256"] != sha(binary)
                or build["cache_sha256"] != sha(compiled / "cache.textproto")
                or build["compiled_bytes"] > BUDGETS[args.mesh]):
            raise ValueError("Offline artifact does not match this replay")

        def load(request, backend, module, devices, options, callbacks):
            if callbacks or [d.id for d in devices] != list(range(int(args.mesh))):
                raise ValueError("Unexpected callbacks or GPU placement")
            return backend.deserialize_executable(binary.read_bytes(), devices, options)

        _compiler.compile_isolated = load
        plan = run_assignment(optimizer, work, assignment, args)
        if plan.compiled_memory != build["compiled_bytes"]:
            raise ValueError("Loaded executable memory differs from the offline compile")
        timing = measure(jax, multihost_utils, plan.executable, work, args.workload)
        plugin = Path(os.environ["NCCL_NET_PLUGIN"])
        digest = sha(plugin)
        if (digest != os.environ["ALICE_PSM2_SHA256"] or os.environ.get("NCCL_NET") != "psm2-nccl"
                or str(plugin.resolve()) not in Path("/proc/self/maps").read_text()):
            raise RuntimeError("Synchronized Cornelis plugin was not loaded on this rank")
        save(dest / f"rank-{rank}.json", {
            **timing, "identity": identity, "executable_sha256": build["executable_sha256"],
            "compiled_bytes": plan.compiled_memory, "rank": rank, "host": socket.gethostname(),
            "gpu": os.environ["CUDA_VISIBLE_DEVICES"], "plugin_sha256": digest,
            "slurm_step": (os.environ["SLURM_JOB_ID"], os.environ["SLURM_STEP_ID"]),
            "bfc_fraction": float(os.environ["XLA_CLIENT_MEM_FRACTION"]),
        })
        multihost_utils.sync_global_devices("alice-measure-done")
    finally:
        jax.distributed.shutdown()


def replay_measurement(target, mesh, workload, build):
    records = sorted((target / "measure").glob("rank-*.json"))
    if not records:
        return {}
    if len(records) != int(mesh):
        return {"status": "incomplete_replay"}
    rows = [read(path) for path in records]
    if (len({(r["host"], r["gpu"]) for r in rows}) != int(mesh)
            or sorted(r["rank"] for r in rows) != list(range(int(mesh)))
            or len({r["plugin_sha256"] for r in rows}) != 1
            or len({tuple(r["slurm_step"]) for r in rows}) != 1
            or {r["bfc_fraction"] for r in rows} != {0.9}):
        raise ValueError(f"{target} has inconsistent rank metadata")
    for row in rows:
        if (row["identity"] != build["identity"]
                or row["executable_sha256"] != build["executable_sha256"]
                or row["compiled_bytes"] != build["compiled_bytes"] or len(row["samples_ns"]) != 5):
            raise ValueError(f"{target} has incomplete or incompatible timings")
    samples = list(map(max, zip(*(r["samples_ns"] for r in rows), strict=True)))
    result = {"status": "ok", "measured_ns": statistics.median(samples),
              "samples_ns": json.dumps(samples), "compiled_bytes": build["compiled_bytes"]}
    if workload != "sft":
        generated = rows[0]["generated_ids"]
        if any(r["generated_ids"] != generated for r in rows):
            raise ValueError(f"{target} has inconsistent generated sequences")
        result.update(generated_ids=json.dumps(generated),
                      a6000_matching_positions=rows[0]["a6000_matching_positions"],
                      a6000_first_mismatch=rows[0]["a6000_first_mismatch"])
    return result


def collect(args):
    fields = ("mesh", "workload", "solver", "seed", "checkpoint", "raw_objective_ns",
              "normalization_ns", "objective_ns", "measured_ns", "status", "samples_ns",
              "compiled_bytes", "generated_ids", "a6000_matching_positions", "a6000_first_mismatch")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for mesh, workload, arm, solver, seed in case_iter():
            trial = trial_dir(args.run, mesh, arm, solver, seed, workload)
            solve = read(trial / "solve.json") if (trial / "solve.json").exists() else None
            for cut in checkpoints(workload, solver, mesh=mesh):
                row = dict(mesh=mesh, workload=workload, solver=solver, seed=seed, checkpoint=cut)
                plan = solve["plans"].get(str(cut)) if solve else None
                if not plan:
                    writer.writerow({**row, "status": "no_incumbent" if solve else "pending"})
                    continue
                target = trial / str(cut) / "portable"
                build_file = target / "compiled/result.json"
                build = read(build_file) if build_file.exists() else {"status": "pending_compile"}
                row.update(raw_objective_ns=plan["raw_objective_ns"],
                           normalization_ns=plan["normalization_ns"], objective_ns=plan["objective_ns"],
                           compiled_bytes=build.get("compiled_bytes"),
                           status="pending_replay" if build["status"] == "ok" else build["status"])
                if build["status"] == "ok":
                    if build["identity"]["plan_sha256"] != plan["assignment_sha256"]:
                        raise ValueError(f"{target} was compiled from a different assignment")
                    row.update(replay_measurement(target, mesh, workload, build))
                writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("compile", "tune", "measure", "collect"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--run", type=Path, required=True)
        if name == "collect":
            cmd.add_argument("--output", type=Path, required=True)
            continue
        cmd.add_argument("--mesh", choices=MESHES, required=True)
        cmd.add_argument("--workload", choices=WORKLOADS["8"], required=True)
        cmd.add_argument("--solver", choices=SOLVERS, required=True)
        cmd.add_argument("--seed", type=int, choices=PILOT_SEEDS, required=True)
        cmd.add_argument("--cutoff", type=int, required=True)
        cmd.add_argument("--checkpoint", type=Path, required=True)
        if name in ("compile", "tune"):
            cmd.add_argument("--cache", type=Path, action="append",
                             help="Compatible Volta autotuning records, in precedence order")
    args = parser.parse_args()
    args.run = args.run.resolve()
    if args.command == "collect":
        collect(args)
        return
    if args.workload not in WORKLOADS[args.mesh]:
        parser.error("workload unavailable on this mesh")
    if args.cutoff not in checkpoints(args.workload, args.solver, mesh=args.mesh):
        parser.error("cutoff unavailable for this solver")
    target, plan, model, identity = prepare(args)
    compile_flags(args, replay=args.command != "compile")
    if args.command == "compile":
        target.mkdir(exist_ok=True, parents=True)
        with (target / "compile.lock").open("a") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            compile_on_cpu(args, target, plan, model, identity)
    else:
        if args.command == "tune":
            dest = target / "tune"
            dest.mkdir(exist_ok=True, parents=True)
            rank = int(os.environ["SLURM_PROCID"])
            if args.cache:
                cache = dest / f"input-{rank}.textproto"
                merge_cache(args.cache, cache)
                add_flags(f'--xla_gpu_load_autotune_results_from="{cache}"')
            add_flags(f'--xla_gpu_dump_autotune_results_to="{dest}/tuning-{rank}.textproto"')
        gpu_run(args, target, plan, model, identity)


if __name__ == "__main__":
    main()

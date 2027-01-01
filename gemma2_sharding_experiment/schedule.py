#!/usr/bin/env python3
"""Submit the Gemma CPU and GPU stages, or dispatch a Slurm array task."""

import argparse
import getpass
from itertools import batched, groupby
import os
from pathlib import Path
import subprocess
import sys

from experiment import HERE, MESHES, SOLVERS, WORKLOADS, case_iter, checkpoints, read, save


REPLAY_BATCH_SIZE = 20
EXTENDED_SOLVE_BATCH_SIZE = 4
MAX_QUEUED_TASKS = 100
ALL_WORKLOADS = WORKLOADS["8"]
REPLAY_MESHES = ("4", "8")


def prepare_meshes(workloads, meshes):
    return tuple(mesh for mesh in meshes if any(work in workloads for work in WORKLOADS[mesh]))


def task_batches(stage, mesh=None, *, workloads=ALL_WORKLOADS, meshes=MESHES, solvers=SOLVERS):
    """Return one group of cases per Slurm array task."""
    cases = (case for case in case_iter() if case.workload in workloads and case.mesh in meshes
             and case.solver in solvers and (mesh is None or case.mesh == mesh))
    if stage == "measure":
        return list(batched(cases, REPLAY_BATCH_SIZE))
    cases_with_budget = ((case, checkpoints(case.workload, case.solver, mesh=case.mesh)[-1]) for case in cases)
    if stage == "solve-long":
        long_cases = (case for case, budget in cases_with_budget if budget == 3600)
        return [batch for _, seeds in groupby(long_cases, key=lambda case: (case.mesh, case.workload))
                for batch in batched(seeds, 3)]
    if stage == "solve-extended":
        return list(batched((case for case, budget in cases_with_budget if budget == 1800),
                            EXTENDED_SOLVE_BATCH_SIZE))
    short = (case for case, budget in cases_with_budget if budget == 300)
    # Keep the short solves for one exported graph together. Each trial
    # still runs in a fresh process.
    return [tuple(seeds) for _, seeds in groupby(short, key=lambda case: (case.mesh, case.workload, case.arm))]


def submit(args, selection, replay_nodes):
    workloads = selection["workloads"]
    meshes = selection["meshes"]
    solvers = selection["solvers"]
    run, checkpoint = args.run.resolve(), args.checkpoint.resolve()
    if not (checkpoint / "config.json").is_file():
        raise FileNotFoundError(checkpoint / "config.json")
    logs = run / "slurm"
    logs.mkdir(parents=True, exist_ok=True)
    record = logs / "submission.json"
    settings = {name: getattr(args, name) for name in (
        "account", "gpu_4_node", "gpu_8_node", "cpu_partition",
        "gpu_partition", "cpu_cpus", "cpu_memory", "solve_parallelism",
    )}
    settings.update(checkpoint=str(checkpoint), python=sys.executable, layout="packed-checkpoints-v2",
                    workloads=list(workloads), meshes=list(meshes), solvers=list(solvers),
                    replay_meshes=list(replay_nodes))
    settings["price_profile"] = os.environ.get("ALICE_PRICE_PROFILE", "campaign")
    if record.is_file():
        previous = read(record)
        previous.setdefault("price_profile", "campaign")
        previous.setdefault("cpu_memory", "256G")  # Memory in earlier submission records.
        if previous != settings:
            raise ValueError(f"{run} already has a different Slurm submission")
    save(record, settings)
    cpu = ["--partition", args.cpu_partition, "--exclusive", f"-c{args.cpu_cpus}",
           f"--mem={args.cpu_memory}"]
    gpu = ["--partition", args.gpu_partition, "--exclusive", "-c24", "--mem=340G",
           "--time=1-00:00:00"]
    common = ["sbatch", "--parsable", "-N1", "-n1", "--no-requeue"]
    if args.account is not None:
        common.extend(["--account", args.account])
    base = [str(HERE / "job.slurm"), sys.executable, str(HERE / "schedule.py")]

    def queue(name, stage, flags, count, parallelism, mesh=None):
        record = logs / f"{name}.id"
        if not record.is_file():
            active = subprocess.check_output(
                ["squeue", "--noheader", "--array", "--format=%i", "--user", getpass.getuser()], text=True,
            ).splitlines()
            if len(active) + count > MAX_QUEUED_TASKS:
                raise SystemExit(
                    f"{name} needs {count} task slots. {len(active)} are in use "
                    f"out of {MAX_QUEUED_TASKS}. Repeat this submission when slots free up."
                )
            command = [*common, "--job-name", f"gemma-{name}",
                       "--output", str(logs / f"{name}-%A_%a.log"), *flags,
                       f"--array=0-{count - 1}%{parallelism}",
                       *base, stage, str(run), str(checkpoint)]
            if mesh:
                command.append(mesh)
            for workload in workloads:
                command.extend(("--workload", workload))
            for selected_mesh in meshes:
                command.extend(("--mesh", selected_mesh))
            for solver in solvers:
                command.extend(("--solver", solver))
            job_id = subprocess.check_output(command, text=True).strip().split(";", 1)[0]
            record.write_text(job_id + "\n")
        job_id = record.read_text().strip()
        print(f"{name} {job_id}")
        return job_id

    long_counts = {mesh: len(task_batches("solve-long", mesh, **selection)) for mesh in meshes}
    extended_counts = {mesh: len(task_batches("solve-extended", mesh, **selection)) for mesh in meshes}
    short_count = len(task_batches("solve-short", **selection))
    replay_counts = {mesh: len(task_batches("measure", mesh, **selection)) for mesh in replay_nodes}
    long_total = sum(long_counts.values())
    extended_total = sum(extended_counts.values())
    total = len(meshes) + long_total + extended_total + short_count + sum(replay_counts.values())
    print(f"Planned Slurm tasks: {total} ({long_total} packed long-solve jobs, "
          f"{extended_total} packed extended-solve jobs, {short_count} packed short-solve jobs)")
    prepare = queue("prepare", "prepare", [*cpu, "--time=00:45:00"], len(meshes), 1)
    solve_flags = [*cpu, "--kill-on-invalid-dep=yes", f"--dependency=afterok:{prepare}"]
    short = None
    if short_count:
        short = queue("solve-short", "solve-short", [*solve_flags, "--time=02:30:00"],
                      short_count, args.solve_parallelism)
    for mesh in meshes:
        solves = []
        if long_counts[mesh]:
            solves.append(queue(f"solve-long{mesh}", "solve-long", [*solve_flags, "--time=03:40:00"],
                                long_counts[mesh], args.solve_parallelism, mesh))
        if extended_counts[mesh]:
            solves.append(queue(f"solve-extended{mesh}", "solve-extended", [*solve_flags, "--time=02:30:00"],
                                extended_counts[mesh], args.solve_parallelism, mesh))
        if short:
            solves.append(short)
        if mesh in replay_counts:
            queue(f"replay{mesh}", "measure", [
                *gpu, "--nodelist", replay_nodes[mesh], f"--gres=gpu:v100:{mesh}",
                "--kill-on-invalid-dep=yes", f"--dependency=afterany:{':'.join(solves)},afterok:{prepare}",
            ], replay_counts[mesh], 1, mesh)


def run_task(stage, run, checkpoint, mesh, selection):
    index = int(os.environ["SLURM_ARRAY_TASK_ID"])
    common = ["--run", run]
    if stage == "prepare":
        device_count = selection["meshes"][index]
        command = [
            sys.executable, str(HERE / "optimize.py"), "prepare",
            *common, "--mesh", device_count, "--checkpoint", checkpoint,
        ]
        for workload in WORKLOADS[device_count]:
            if workload in selection["workloads"]:
                command.extend(("--workload", workload))
        os.execv(sys.executable, command)
    failed = False
    for case in task_batches(stage, mesh, **selection)[index]:
        trial = [*common, "--mesh", case.mesh, "--workload", case.workload,
                 "--arm", case.arm, "--solver", case.solver, "--seed", str(case.seed)]
        if stage == "measure":
            command = [str(HERE / "measure.py"), *trial, "--checkpoint", checkpoint]
        else:
            command = [str(HERE / "optimize.py"), "solve", *trial]
        print(f"{stage} {case.mesh}-GPU {case.workload} {case.arm} {case.solver} seed {case.seed}", flush=True)
        if subprocess.run([sys.executable, *command]).returncode:
            failed = True
    if failed:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    start = commands.add_parser("submit", help="Submit the selected workloads and replays")
    start.add_argument("--run", type=Path, required=True)
    start.add_argument("--checkpoint", type=Path, required=True)
    start.add_argument("--account", help="Override the Slurm account default")
    start.add_argument("--gpu-4-node")
    start.add_argument("--gpu-8-node", help="Single-host legacy diagnostic")
    start.add_argument("--legacy-gpu-replay", action="store_true",
                       help="Explicitly request the earlier single-host live replay workflow")
    start.add_argument("--replay-mesh", choices=REPLAY_MESHES, action="append",
                       help="GPU mesh to replay on the cluster. Repeat to select both (default: both when applicable)")
    start.add_argument("--cpu-partition", default="b_standard")
    start.add_argument("--cpu-cpus", type=int, default=48)
    start.add_argument("--cpu-memory", default="0",
                       help="Memory per CPU export or solve (default: %(default)s)")
    start.add_argument("--gpu-partition", default="s_mgx1")
    start.add_argument("--solve-parallelism", type=int, default=2)
    for stage in ("prepare", "solve-long", "solve-extended", "solve-short", "measure"):
        task = commands.add_parser(stage)
        task.add_argument("run")
        task.add_argument("checkpoint")
        task.add_argument("mesh", nargs="?")
    for command in commands.choices.values():
        command.add_argument("--workload", choices=ALL_WORKLOADS, action="append",
                             help="Select workloads. Repeat to select several (default: all)")
        command.add_argument("--mesh", choices=MESHES, action="append", dest="meshes",
                             help="Select meshes. Repeat to select several (default: all)")
        command.add_argument("--solver", choices=SOLVERS, action="append",
                             help="Select solvers. Repeat to select both (default: both)")
    args = parser.parse_args()
    workloads = tuple(work for work in ALL_WORKLOADS if work in (args.workload or ALL_WORKLOADS))
    requested_meshes = tuple(mesh for mesh in MESHES if mesh in (args.meshes or MESHES))
    meshes = prepare_meshes(workloads, requested_meshes)
    if not meshes:
        parser.error("no selected workloads run on the selected meshes")
    selection = {
        "workloads": workloads, "meshes": meshes,
        "solvers": tuple(solver for solver in SOLVERS if solver in (args.solver or SOLVERS)),
    }
    if args.command == "submit":
        if args.solve_parallelism < 1:
            parser.error("--solve-parallelism must be positive")
        if (args.replay_mesh or args.gpu_4_node or args.gpu_8_node) and not args.legacy_gpu_replay:
            start.error("Use --legacy-gpu-replay for the single-host live replay options")
        replay_nodes = {}
        for mesh in (REPLAY_MESHES if args.legacy_gpu_replay else ()):
            if args.replay_mesh and mesh not in args.replay_mesh:
                continue
            if not task_batches("measure", mesh, **selection):
                if args.replay_mesh:
                    start.error(f"no selected workloads can replay on mesh {mesh}")
                continue
            node = getattr(args, f"gpu_{mesh}_node")
            if not node:
                start.error(f"--gpu-{mesh}-node is required for mesh {mesh} replays")
            replay_nodes[mesh] = node
        submit(args, selection, replay_nodes)
    else:
        run_task(args.command, args.run, args.checkpoint, args.mesh, selection)


if __name__ == "__main__":
    main()

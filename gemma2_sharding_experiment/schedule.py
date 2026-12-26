#!/usr/bin/env python3
"""Submit the Gemma CPU and GPU stages, or dispatch a Slurm array task."""

import argparse
import getpass
from itertools import batched, groupby
import os
from pathlib import Path
import subprocess
import sys

from experiment import HERE, MESHES, case_iter, checkpoints, read, save


REPLAY_BATCH_SIZE = 20
MAX_QUEUED_TASKS = 100


def task_batches(stage, mesh=None):
    """Return one group of cases per Slurm array task."""
    cases = list(case_iter())
    if stage == "measure":
        return list(batched((case for case in cases if case.mesh == mesh), REPLAY_BATCH_SIZE))
    if stage == "solve-long":
        return [(case,) for case in cases if case.mesh == mesh
                and checkpoints(case.workload, case.solver)[-1] == 3600]
    short = (case for case in cases if checkpoints(case.workload, case.solver)[-1] == 300)
    # Keep the short solves for one exported graph together. Each seed
    # still runs in a fresh process, including both solvers for inference.
    return [tuple(seeds) for _, seeds in groupby(short, key=lambda case: (case.mesh, case.workload, case.arm))]


def submit(args):
    run, checkpoint = args.run.resolve(), args.checkpoint.resolve()
    if not (checkpoint / "config.json").is_file():
        raise FileNotFoundError(checkpoint / "config.json")
    logs = run / "slurm"
    logs.mkdir(parents=True, exist_ok=True)
    record = logs / "submission.json"
    settings = {name: getattr(args, name) for name in (
        "account", "gpu_4_node", "gpu_8_node", "cpu_partition",
        "gpu_partition", "cpu_memory", "solve_parallelism",
    )}
    settings.update(checkpoint=str(checkpoint), python=sys.executable, layout="packed-training-inference")
    if record.is_file():
        previous = read(record)
        previous.setdefault("cpu_memory", "256G")  # Memory in earlier submission records.
        if previous != settings:
            raise ValueError(f"{run} already has a different Slurm submission")
    save(record, settings)
    cpu = ["--partition", args.cpu_partition, "-c8", "--hint=nomultithread", f"--mem={args.cpu_memory}"]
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
            job_id = subprocess.check_output(command, text=True).strip().split(";", 1)[0]
            record.write_text(job_id + "\n")
        job_id = record.read_text().strip()
        print(f"{name} {job_id}")
        return job_id

    long_counts = {mesh: len(task_batches("solve-long", mesh)) for mesh in MESHES}
    short_count = len(task_batches("solve-short"))
    replay_counts = {mesh: len(task_batches("measure", mesh)) for mesh in ("4", "8")}
    long_total = sum(long_counts.values())
    total = len(MESHES) + long_total + short_count + sum(replay_counts.values())
    print(f"Planned Slurm tasks: {total} ({long_total} individual long solves, "
          f"{short_count} packed short-solve jobs)")
    prepare = queue("prepare", "prepare", [*cpu, "--time=00:45:00"], len(MESHES), 1)
    solve_flags = [*cpu, "--kill-on-invalid-dep=yes", f"--dependency=afterok:{prepare}"]
    short = queue("solve-short", "solve-short", [*solve_flags, "--time=02:30:00"],
                  short_count, args.solve_parallelism)
    replay_nodes = {"4": args.gpu_4_node, "8": args.gpu_8_node}
    for mesh in MESHES:
        long = queue(f"solve-long{mesh}", "solve-long", [*solve_flags, "--time=01:35:00"],
                     long_counts[mesh], args.solve_parallelism, mesh)
        if mesh in replay_nodes:
            queue(f"replay{mesh}", "measure", [
                *gpu, "--nodelist", replay_nodes[mesh], f"--gres=gpu:v100:{mesh}",
                "--kill-on-invalid-dep=yes", f"--dependency=afterany:{long}:{short},afterok:{prepare}",
            ], replay_counts[mesh], 1, mesh)


def run_task(stage, run, checkpoint, mesh):
    index = int(os.environ["SLURM_ARRAY_TASK_ID"])
    common = ["--run", run]
    if stage == "prepare":
        device_count = tuple(MESHES)[index]
        os.execv(sys.executable, [
            sys.executable, str(HERE / "optimize.py"), "prepare",
            *common, "--mesh", device_count, "--checkpoint", checkpoint,
        ])
    failed = False
    for case in task_batches(stage, mesh)[index]:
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
    start = commands.add_parser("submit", help="Submit the complete experiment")
    start.add_argument("--run", type=Path, required=True)
    start.add_argument("--checkpoint", type=Path, required=True)
    start.add_argument("--account", help="Override the Slurm account default")
    start.add_argument("--gpu-4-node", required=True)
    start.add_argument("--gpu-8-node", required=True)
    start.add_argument("--cpu-partition", default="b_standard")
    start.add_argument("--cpu-memory", default="112G",
                       help="Memory per CPU export or solve (default: %(default)s)")
    start.add_argument("--gpu-partition", default="s_mgx1")
    start.add_argument("--solve-parallelism", type=int, default=2)
    for stage in ("prepare", "solve-long", "solve-short", "measure"):
        task = commands.add_parser(stage)
        task.add_argument("run")
        task.add_argument("checkpoint")
        task.add_argument("mesh", nargs="?")
    args = parser.parse_args()
    if args.command == "submit":
        if args.solve_parallelism < 1:
            parser.error("--solve-parallelism must be positive")
        submit(args)
    else:
        run_task(args.command, args.run, args.checkpoint, args.mesh)


if __name__ == "__main__":
    main()

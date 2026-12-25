#!/usr/bin/env python3
"""Submit the Gemma CPU and GPU stages, or dispatch a Slurm array task."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

from experiment import HERE, MESHES, case_iter, read, save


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
    settings.update(checkpoint=str(checkpoint), python=sys.executable)
    if record.is_file():
        previous = read(record)
        previous.setdefault("cpu_memory", "256G")  # Memory in earlier submission records.
        if previous != settings:
            raise ValueError(f"{run} already has a different Slurm submission")
    save(record, settings)
    cpu = ["--partition", args.cpu_partition, "-c8", "--hint=nomultithread", f"--mem={args.cpu_memory}"]
    gpu = ["--partition", args.gpu_partition, "--exclusive", "-c24", "--mem=340G",
           "--time=02:40:00"]
    common = ["sbatch", "--parsable", "-N1", "-n1", "--no-requeue"]
    if args.account is not None:
        common.extend(["--account", args.account])
    base = [str(HERE / "job.slurm"), sys.executable, str(HERE / "schedule.py")]

    def queue(name, stage, flags, mesh=None):
        record = logs / f"{name}.id"
        if not record.is_file():
            command = [*common, "--job-name", f"gemma-{name}",
                       "--output", str(logs / f"{name}-%A_%a.log"), *flags,
                       *base, stage, str(run), str(checkpoint)]
            if mesh:
                command.append(mesh)
            job_id = subprocess.check_output(command, text=True).strip().split(";", 1)[0]
            record.write_text(job_id + "\n")
        job_id = record.read_text().strip()
        print(f"{name} {job_id}")
        return job_id

    prepare = queue("prepare", "prepare", [*cpu, "--time=00:45:00", f"--array=0-{len(MESHES) - 1}%1"])
    trials = list(case_iter())
    solve = queue("solve", "solve", [
        *cpu, "--time=01:35:00", f"--array=0-{len(trials) - 1}%{args.solve_parallelism}",
        "--kill-on-invalid-dep=yes", f"--dependency=afterok:{prepare}",
    ])
    for mesh, node in (("4", args.gpu_4_node), ("8", args.gpu_8_node)):
        count = sum(case[0] == mesh for case in trials)
        queue(f"replay{mesh}", "measure", [
            *gpu, "--nodelist", node, f"--gres=gpu:v100:{mesh}", f"--array=0-{count - 1}%1",
            "--kill-on-invalid-dep=yes", f"--dependency=afterany:{solve},afterok:{prepare}",
        ], mesh)


def run_task(stage, run, checkpoint, mesh):
    index = int(os.environ["SLURM_ARRAY_TASK_ID"])
    common = ["--run", run]
    if stage == "prepare":
        device_count = tuple(MESHES)[index]
        command = ["optimize.py", "prepare", *common, "--mesh", device_count, "--checkpoint", checkpoint]
    else:
        cases = [case for case in case_iter() if not mesh or case[0] == mesh]
        device_count, arm, solver, seed = cases[index]
        trial = [*common, "--mesh", device_count, "--arm", arm, "--solver", solver, "--seed", str(seed)]
        command = (["optimize.py", "solve", *trial] if stage == "solve"
                   else ["measure.py", *trial, "--checkpoint", checkpoint])
    os.execv(sys.executable, [sys.executable, str(HERE / command[0]), *command[1:]])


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
    for stage in ("prepare", "solve", "measure"):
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

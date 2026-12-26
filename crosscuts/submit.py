"""Submit the paired convergence and lower-bound study from the repository root."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

from prepare import PAIRS, ROOT, SEEDS
from trial import WORK, mapping


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmarks", type=Path, default=ROOT.parent / "benchmarks")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    os.chdir(ROOT)
    os.environ.update(PYTHON=sys.executable, IOPDDL_BENCHMARK_DIR=str(args.benchmarks.resolve()))
    log = WORK / "logs"
    if not args.dry_run:
        if (WORK / "runs").exists() or (WORK / "bounds").exists():
            parser.error("Use a fresh work directory to avoid mixing trials")
        log.mkdir(exist_ok=True, parents=True)
        for binary in ("seeded_contest", "iopddl"):
            if not os.access(ROOT / "crosscuts/bin" / binary, os.X_OK):
                parser.error("Run crosscuts/setup.sh first")

    def submit(name, command, dependencies=()):
        cmd = ["sbatch", "--parsable", "-J", name]
        if dependencies:
            cmd += ["--kill-on-invalid-dep=yes", "--dependency=afterok:" + ":".join(dependencies)]
        if args.dry_run:
            print(*cmd, *command)
            return name
        job = subprocess.check_output(cmd + command, text=True).strip().split(";")[0]
        with (WORK / "jobs.txt").open("a") as out:
            print(name, job, file=out)
        print(name, job, flush=True)
        return job

    prep = submit("cc-prepare", ["crosscuts/prepare.slurm"])
    tasks = range(len(PAIRS) * 4 * len(SEEDS))

    def submit_trials(solver, variants, name, ram, minutes, maximum):
        indices = [str(t) for t in tasks if mapping(solver, t)[1] in variants]
        options = ["--exclusive"] if ram == "0" else []
        return submit(
            name,
            [
                f"--array={','.join(indices)}%{maximum}",
                "-c8",
                f"--mem={ram}",
                f"--time={minutes}",
                *options,
                "crosscuts/run.slurm",
                "trial",
                solver,
            ],
            [prep],
        )

    match = submit_trials("iopddl", ("node", "both"), "cc-matches", "32G", 9, 32)
    control = submit_trials("iopddl", ("none", "oracle"), "cc-controls", "32G", 9, 32)
    native = submit_trials("xla", ("full", "node", "oracle"), "cc-xla", "64G", 20, 24)
    large = submit_trials("xla", ("both",), "cc-xla-big", "0", 23, 6)
    # The I/R resharding model (task 7) needs fewer LP replicas to fit in RAM.
    bounds = []
    for indices, workers in [("0-6", 24), ("7", 8)]:
        bounds.append(
            submit(
                "cc-bound",
                [
                    f"--array={indices}",
                    f"-c{workers}",
                    "--exclusive",
                    "--mem=0",
                    "--time=68",
                    "crosscuts/run.slurm",
                    "lower",
                    "--workers",
                    str(workers),
                ],
                [match],
            )
        )
    submit(
        "cc-report",
        [
            "-c1",
            "--mem=4G",
            "--time=10",
            "--output=crosscuts/work/logs/report-%j.log",
            '--wrap="$PYTHON" -B crosscuts/report.py --collect --results crosscuts/work/results',
        ],
        [native, large, *bounds, control],
    )


if __name__ == "__main__":
    main()

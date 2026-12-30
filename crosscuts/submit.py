"""Submit the paired convergence and lower-bound study from the repository root."""

import argparse
import os
from pathlib import Path
import subprocess

from prepare import PAIRS, ROOT, SEEDS
from pricing import solver_for
from trial import WORK, mapping


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmarks", type=Path, default=ROOT.parent / "benchmarks")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--xla-only", action="store_true", help="Reuse archived IOPDDL runs and bounds")
    args = parser.parse_args()
    os.chdir(ROOT)
    os.environ.update(PYTHON=str(ROOT / ".venv-cpu/bin/python"), IOPDDL_BENCHMARK_DIR=str(args.benchmarks.resolve()))
    log = WORK / "logs"
    if not args.dry_run:
        if (WORK / "runs").exists() or (WORK / "bounds").exists():
            parser.error("Use a fresh work directory to avoid mixing trials")
        log.mkdir(exist_ok=True, parents=True)
        subprocess.run(["bash", "crosscuts/setup.sh"], check=True)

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

    native = submit_trials("xla", ("full", "node", "oracle"), "cc-xla", "64G", 20, 24)
    large = submit_trials("xla", ("both",), "cc-xla-big", "0", 23, 6)
    dependencies = [native, large]
    if not args.xla_only:
        match = submit_trials("iopddl", ("node", "both"), "cc-matches", "32G", 9, 32)
        control = submit_trials("iopddl", ("none", "oracle"), "cc-controls", "32G", 9, 32)
        # Toulbar2 uses the saved plan. CP-SAT needs the fresh IOPDDL trials.
        # I/R node + resharding needs fewer CP-SAT workers to fit in RAM.
        batches = {}
        for variant in ("node", "both"):
            for i, pair in enumerate(PAIRS):
                task = i if variant == "node" else i + len(PAIRS)
                workers = 8 if (pair, variant) == ("IR", "both") else 24
                solver = solver_for(pair, variant)
                if solver == "toulbar":
                    workers = 1
                batches.setdefault((solver, workers), []).append(str(task))

        bounds = []
        for (solver, workers), indices in batches.items():
            toulbar = solver == "toulbar"
            resources = ["--mem=8G"] if toulbar else ["--exclusive", "--mem=0"]
            bounds.append(
                submit(
                    "cc-toulbar" if toulbar else "cc-bound",
                    [
                        f"--array={','.join(indices)}",
                        f"-c{workers}",
                        *resources,
                        "--time=68",
                        "crosscuts/run.slurm",
                        "lower",
                        "--workers",
                        str(workers),
                    ],
                    [prep if toulbar else match],
                )
            )
        dependencies.extend([*bounds, control])
    mode = "--xla-only" if args.xla_only else "--collect"
    submit(
        "cc-report",
        [
            "-c1",
            "--mem=4G",
            "--time=10",
            "--output=crosscuts/work/logs/report-%j.log",
            f'--wrap="$PYTHON" -B crosscuts/report.py {mode} --results crosscuts/work/results',
        ],
        dependencies,
    )


if __name__ == "__main__":
    main()

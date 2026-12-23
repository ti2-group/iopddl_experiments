"""Reproduce the paper lower bounds, one fixed solver per benchmark."""
import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import importlib.machinery
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
INSTANCES = "ABCDEFGHIJKLMNOPQRSTUVWXY"
DEFAULT_INPUT = HERE.parents[1] / "benchmarks"
FIELDS = ["instance", "solver", "seed", "lower_bound", "bound_s", "runtime_s",
          "limit_s", "status", "peak_rss_mib", "rss_source"]


def read_problem(directory, instance, expected_hash):
    name = f"asplos-2025-iopddl-{instance}.json"
    for suffix in ("", ".gz", ".zst"):
        path = directory / (name + suffix)
        if path.is_file():
            break
    else:
        raise FileNotFoundError(f"Missing {directory / name} (.gz and .zst also supported)")
    if suffix == ".zst":
        raw = subprocess.check_output(["zstd", "-qdc", path])
    elif suffix == ".gz":
        with gzip.open(path) as stream:
            raw = stream.read()
    else:
        raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_hash:
        raise ValueError(f"{path} differs from the original benchmark")
    return json.loads(raw)["problem"]


def evaluate(problem, strategies):
    """Check all half-open memory intervals and return the original integer cost."""
    nodes, edges = problem["nodes"], problem["edges"]
    total = 0
    delta = defaultdict(int)
    for choice, costs, usages, (a, b) in zip(
        strategies, nodes["costs"], nodes["usages"], nodes["intervals"], strict=True
    ):
        if type(choice) is not int or not 0 <= choice < len(costs):
            raise ValueError("Invalid strategy")
        total += costs[choice]
        delta[a] += usages[choice]
        delta[b] -= usages[choice]
    for (i, j), costs in zip(edges["nodes"], edges["costs"], strict=True):
        total += costs[strategies[i] * len(nodes["costs"][j]) + strategies[j]]
    if not 0 <= total < 10**18:
        raise ValueError("Forbidden choice or invalid cost")
    usage = 0
    for t in sorted(delta):
        usage += delta[t]
        if usage > problem["usage_limit"]:
            raise ValueError(f"Memory limit violated at time {t}")
    return total


def build():
    dest = HERE / "build"
    subprocess.run(["cmake", "-S", HERE, "-B", dest, "-DCMAKE_BUILD_TYPE=Release",
                    f"-DPython_EXECUTABLE={sys.executable}"], check=True)
    subprocess.run(["cmake", "--build", dest, "-j", "4"], check=True)


def run(instance, args, start, begin):
    problem = read_problem(args.benchmarks, instance, start["sha256"])
    if evaluate(problem, start["strategies"]) != start["cost"]:
        raise ValueError("Seed plan cost differs from the archived cost")

    best, reached = 0, None
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / f"{instance}.log").open("w") as log:
        def write(**event):
            print(json.dumps(event, separators=(",", ":")), file=log, flush=True)

        def remaining():
            return args.seconds - (time.monotonic() - begin)

        def emit(lower, source, sweep=0):
            nonlocal best, reached
            elapsed = time.monotonic() - begin
            if lower > start["cost"]:
                raise ArithmeticError("Dual exceeds validated upper bound")
            if lower <= best or elapsed > args.seconds:
                return
            best, reached = lower, round(elapsed, 6)
            write(event="bound", seconds=reached, lower=best, source=source, sweep=sweep)

        info = dict(instance=instance, solver=start["solver"], seed=start["seed"], limit_s=args.seconds)
        write(event="start", **info, upper=start["cost"], job=os.getenv("SLURM_JOB_ID"))
        if start["solver"] == "cp_sat":
            from cp_sat import solve
            status = solve(problem, start, remaining, emit, evaluate)
        else:
            sys.path.insert(0, str(HERE / "build"))
            import _toulbar
            status = _toulbar.solve(problem, start, remaining, emit)
        if reached is None:
            raise TimeoutError("No positive lower bound observed within the budget")
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        summary = dict(**info, lower_bound=best, bound_s=reached,
                       runtime_s=round(time.monotonic() - begin, 6), status=status,
                       peak_rss_mib=round(rss / (2**20 if sys.platform == "darwin" else 1024), 2),
                       rss_source="getrusage")
        write(event="result", **summary)
    print(json.dumps(summary), flush=True)


def summarize(directory):
    rows = []
    for path in sorted(directory.glob("?.log")):
        lines = path.read_text().splitlines()
        last = json.loads(lines[-1]) if lines else {}
        if last.get("event") != "result" or last["instance"] != path.stem:
            raise ValueError(f"Incomplete run in {path}")
        rows.append(last)
    if not rows:
        raise FileNotFoundError(f"No completed logs under {directory}")
    with (directory / "bounds.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, FIELDS, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(directory / "bounds.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("instances", nargs="*", metavar="ID", help="One or more letters A–Y")
    parser.add_argument("--all", action="store_true", help="Run all 25 in order")
    parser.add_argument("--benchmarks", type=Path,
                        default=os.environ.get("IOPDDL_BENCHMARK_DIR", DEFAULT_INPUT))
    parser.add_argument("--output", type=Path, default=HERE / "runs", help="Log directory")
    parser.add_argument("--seconds", type=int, default=3600, help="Wall budget per instance")
    parser.add_argument("--build", action="store_true", help="Compile the bundled Toulbar2 driver")
    parser.add_argument("--summary", action="store_true", help="Collect finished logs into bounds.csv")
    parser.add_argument("--slurm", action="store_true", help="Submit the selected instances to Slurm")
    args = parser.parse_args()
    if args.output.resolve() == HERE / "logs":
        parser.error("Choose a different output directory to protect the published logs")
    if args.summary:
        return summarize(args.output)
    if args.build:
        build()
    if not args.instances and not args.all:
        if args.build:
            return
        parser.error("Provide instance letters or --all")
    if args.seconds <= 0 or (args.instances and args.all):
        parser.error("Use a positive timeout and either instance letters or --all")
    ids = list(INSTANCES) if args.all else list(dict.fromkeys(i.upper() for i in args.instances))
    if not set(ids) <= set(INSTANCES):
        parser.error("Instance letters must be A–Y")
    begin = time.monotonic()
    solutions = json.loads((HERE / "solutions.json").read_bytes())
    needs_toulbar = any(solutions[i]["solver"] == "toulbar" for i in ids)
    if needs_toulbar and not any((HERE / "build" / ("_toulbar" + suffix)).is_file()
                                 for suffix in importlib.machinery.EXTENSION_SUFFIXES):
        parser.error("Compile Toulbar2 once with 'uv run lower_bounds/run.py --build'")
    options = ["--seconds", str(args.seconds), "--benchmarks", str(args.benchmarks.resolve()),
               "--output", str(args.output.resolve())]
    if args.slurm:
        args.output.mkdir(parents=True, exist_ok=True)
        for solver, cpus, ram in (("toulbar", 1, "32G"), ("cp_sat", 24, "64G")):
            indices = [str(INSTANCES.index(i)) for i in ids if solutions[i]["solver"] == solver]
            if indices:
                subprocess.run(["sbatch", f"--array={','.join(indices)}", f"--cpus-per-task={cpus}",
                                f"--mem={ram}", f"--time={(args.seconds + 59) // 60 + 5}",
                                f"--output={args.output}/slurm-%A_%a.out", HERE / "run.slurm",
                                sys.executable, HERE / "run.py", *options], check=True)
    elif len(ids) == 1:
        run(ids[0], args, solutions[ids[0]], begin)
    else:
        # Separate processes isolate the native global state and peak RSS.
        for instance in ids:
            subprocess.run([sys.executable, __file__, instance, *options], check=True)
        if args.all:
            summarize(args.output)


if __name__ == "__main__":
    main()

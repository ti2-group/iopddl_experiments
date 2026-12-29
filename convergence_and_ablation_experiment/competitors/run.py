"""Run one isolated solver trial and validate every recorded incumbent."""
import gzip
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import time
import traceback

METHODS = ("morozov", "uppsala", "aoyama", "lens")
SEEDS = (1, 43, 1457, 789, 2468, 3579, 9876, 5432, 6543, 8765)
INSTANCES = "PQABCDEFGHIJKLMNORSTUVWXY"
MOROZOV_EXTRA_INSTANCES = "PQVCDEFHLMOY"
MOROZOV_EXTRA_PHASE = "morozov_extra"
MOROZOV_NO_CUTOFF_PHASE = "morozov_no_cutoff"
MOROZOV_PHASE_INSTANCES = {
    MOROZOV_EXTRA_PHASE: MOROZOV_EXTRA_INSTANCES,
    MOROZOV_NO_CUTOFF_PHASE: "NRTUX",
}
REPO = Path(__file__).resolve().parent
BENCHMARKS = Path(os.environ.get("IOPDDL_BENCHMARK_DIR", REPO.parents[2] / "benchmarks")).resolve()
OUTPUT = Path(os.environ.get("IOPDDL_COMPETITOR_OUT", REPO / "runs")).resolve()
BUILD = Path(os.environ.get("IOPDDL_COMPETITOR_BUILD", REPO / "build")).resolve()
TRACE_LINE = re.compile(rb"(\d+) (-?\d+) (\[[\d, -]*\])\n")
FINAL_LINE = re.compile(rb"\[[\d, -]*\]")


def select_trial(task, phase):
    if phase == "smoke":
        return METHODS[task % 4], ("G", "A")[task // 4], 1, 12
    instance_index, offset = divmod(task, len(METHODS) * len(SEEDS))
    method, seed = divmod(offset, len(SEEDS))
    instances = MOROZOV_PHASE_INSTANCES.get(phase, INSTANCES)
    instance = instances[instance_index]
    budget = 60 * (1 + (ord(instance) - ord("A")) // 5)
    if phase in MOROZOV_PHASE_INSTANCES and METHODS[method] != "morozov":
        raise ValueError(f"{phase} only runs Morozov")
    if phase == MOROZOV_EXTRA_PHASE:
        budget = budget * 3 // 2
    return METHODS[method], instance, SEEDS[seed], budget


def limit_affinity():
    permitted = sorted(os.sched_getaffinity(0))
    cores = {}
    for cpu in permitted:
        topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        package = (topology / "physical_package_id").read_text().strip()
        core = (topology / "core_id").read_text().strip()
        cores.setdefault((package, core), cpu)
    if len(cores) < 8:
        raise RuntimeError(f"Expected eight physical cores, found {len(cores)}")
    chosen = list(cores.values())[:8]
    os.sched_setaffinity(0, chosen)
    return chosen


def evaluate(benchmark, candidates, crosscheck):
    command = [str(BUILD / "lens/convergence_validate"), str(benchmark)]
    env = dict(os.environ)
    if crosscheck:
        env["IOPDDL_CONVERGENCE_CROSSCHECK"] = "1"
    values = subprocess.run(command, env=env, input=b"\n".join(candidates) + b"\n",
                            stdout=subprocess.PIPE, check=True).stdout.splitlines()
    if len(values) != len(candidates):
        raise RuntimeError(f"Validator returned {len(values)} costs for {len(candidates)} solutions")
    return [int(value) if not value.startswith(b"INVALID ") else value.decode() for value in values]


def run(task, phase):
    method, instance, seed, budget = select_trial(task, phase)
    cpus = limit_affinity()
    out = OUTPUT / phase / method / instance
    out.mkdir(parents=True, exist_ok=True)
    tag = out / f"seed-{seed}"
    compressed = BENCHMARKS / f"asplos-2025-iopddl-{instance}.json.zst"
    build = "morozov_no_cutoff" if phase == MOROZOV_NO_CUTOFF_PHASE else method
    executable = BUILD / build / ("main" if method == "morozov" else "iopddl")

    with tempfile.TemporaryDirectory(prefix="iopddl-convergence-") as work:
        work = Path(work)
        benchmark, trace, stdout_path = work / "problem.json", work / "trace", work / "stdout"
        with benchmark.open("wb") as stream:
            subprocess.run(["zstd", "-qdc", str(compressed)],
                           stdout=stream, check=True)
        env = dict(os.environ, IOPDDL_CONVERGENCE_TRACE=str(trace), IOPDDL_CONVERGENCE_SEED=str(seed))
        with stdout_path.open("wb") as stdout, tag.with_suffix(".stderr").open("wb") as stderr:
            started = int(time.monotonic() * 1e9)
            try:
                status = subprocess.run([str(executable), str(benchmark), str(budget)], cwd=str(work), env=env,
                                        stdout=stdout, stderr=stderr, timeout=budget + 30).returncode
            except subprocess.TimeoutExpired:
                status = 124
            ended = int(time.monotonic() * 1e9)
        stdout = stdout_path.read_bytes()
        last = stdout.splitlines()[-1].strip() if stdout.splitlines() else b""
        final = last if FINAL_LINE.fullmatch(last) and last != b"[]" else None
        trace_data = trace.read_bytes() if trace.exists() else b""
        records = TRACE_LINE.findall(trace_data)
        if trace_data.count(b"\n") != len(records):
            raise RuntimeError(f"Malformed trace for {method} {instance} {seed}")
        candidates = [solution for _, _, solution in records] + ([final] if final else [])
        scores = evaluate(benchmark, candidates, phase == "smoke") if candidates else []
        events, invalid, mismatched = [], [], 0
        best = None
        for (found, reported, _), score in sorted(zip(records, scores), key=lambda row: int(row[0][0])):
            seconds = (int(found) - started) / 1e9
            if seconds < 0:
                raise RuntimeError(f"Monotonic clocks disagree for {method} {instance} {seed}")
            if isinstance(score, str):
                invalid.append(score)
                continue
            mismatched += score != int(reported)
            if best is None or score < best:
                events.append([seconds, score])
                best = score
        final_cost = scores[-1] if final is not None else None
        elapsed = (ended - started) / 1e9
        if isinstance(final_cost, int) and (best is None or final_cost < best):
            events.append([elapsed, final_cost])

    result = dict(method=method, instance=instance, seed=seed, budget=budget, events=events,
                  elapsed=elapsed, exit_code=status, final_cost=final_cost, invalid_count=len(invalid),
                  first_invalid=invalid[0] if invalid else None, mismatched_cost_count=mismatched,
                  host=socket.gethostname(), cpus=cpus, slurm_job=os.environ.get("SLURM_JOB_ID"))
    with gzip.open(str(tag.with_suffix(".trace.gz")), "wb", compresslevel=1) as stream:
        stream.write(trace_data)
    with gzip.open(str(tag.with_suffix(".stdout.gz")), "wb", compresslevel=1) as stream:
        stream.write(stdout)
    temporary = tag.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result) + "\n")
    temporary.replace(tag.with_suffix(".json"))
    print(json.dumps({key: value for key, value in result.items() if key != "events"}), flush=True)


def run_group(task, phase="full"):
    method_index, seed_index = divmod(task, len(SEEDS))
    method, seed = METHODS[method_index], SEEDS[seed_index]
    width = len(METHODS) * len(SEEDS)
    failures = []
    instances = MOROZOV_PHASE_INSTANCES.get(phase, INSTANCES)
    for index, instance in enumerate(instances):
        result = OUTPUT / phase / method / instance / f"seed-{seed}.json"
        if result.exists():
            continue
        try:
            run(index * width + task, phase)
        except Exception as error:
            traceback.print_exc()
            failures.append((instance, str(error)))
    if failures:
        raise RuntimeError(f"Unfinished trials for {method} seed {seed}: {failures}")


if __name__ == "__main__":
    task, phase = int(sys.argv[1]), sys.argv[2]
    if phase == "group":
        run_group(task)
    elif phase in MOROZOV_PHASE_INSTANCES:
        run_group(task, phase)
    else:
        run(task, phase)

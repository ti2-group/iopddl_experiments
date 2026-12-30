"""One native OpenXLA trial per exclusive allocation. Only score validated vectors."""
from pathlib import Path
import gzip
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent
OUTPUT = Path(os.environ.get("IOPDDL_XLA_OUT", ROOT / "output/ortools-9.12")).resolve()
SEEDS = (1, 43, 1457, 789, 2468, 3579, 9876, 5432, 6543, 8765)
INSTANCES = "ABCDEFGHIJKLMNOPQRSTUVWXY"
# Across seeds rotate through all 25 before replaying a problem.
ORDER = "APYQBXW" + "".join(i for i in INSTANCES if i not in "APYQBXW")
ARMS = {"native": (1,), "segment": (1, 2)}
BINARY = ROOT.parents[1] / ".venv-cpu/bin/jax-iopddl-contest"
sys.path.insert(0, str(ROOT.parents[1]))
from lower_bounds.run import evaluate

BENCHMARKS = Path(os.getenv("BENCHMARKS", ROOT.parents[2] / "benchmarks"))


def budget(instance):
    return 60 * (1 + INSTANCES.index(instance) // 5)


def trial(task):
    seed, index = divmod(task, len(ORDER))
    return ORDER[index], SEEDS[seed]


def affinity():
    cores = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        path = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        key = tuple((path / field).read_text().strip()
                    for field in ("physical_package_id", "core_id"))
        cores.setdefault(key, cpu)
    if len(cores) < 8:
        raise RuntimeError(f"Only {len(cores)} physical cores")
    os.sched_setaffinity(0, list(cores.values())[:8])
    return sorted(os.sched_getaffinity(0))


def cgroup_peak():
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        hierarchy, controller, path = line.split(":", 2)
        if f"/job_{os.getenv('SLURM_JOB_ID')}/" not in path:
            continue
        if controller == "memory":
            metric = Path("/sys/fs/cgroup/memory" + path, "memory.max_usage_in_bytes")
        elif hierarchy == "0":
            metric = Path("/sys/fs/cgroup" + path, "memory.peak")
        else:
            continue
        if metric.is_file():
            return int(metric.read_text())
    return None


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def checkpoint(events, clock, deadline):
    eligible = [e for e in events if e["cost"] is not None and
                e[clock] is not None and 0 <= e[clock] <= deadline]
    return min(eligible, key=lambda e: (e["cost"], e[clock]), default=None)


def score(problem, out, setup, elapsed, returned, limits):
    # Preserve the arrival time of each original vector. A final driver response
    # is also scored at the time the process returns.
    traces = out / "events.txt"
    data = traces.read_bytes().splitlines(keepends=True) if traces.exists() else []
    records = [(float(t), p.strip()) for line in data if line.endswith(b"]\n")
               for t, p in [line.split(b" ", 1)]]
    if returned is not None and not records:
        raise RuntimeError(f"Missing incumbent trace in {out}")
    if returned is not None:
        records.append((elapsed, json.dumps(returned, separators=(",", ":")).encode()))
    events = []
    if records:
        graph = json.loads(problem.read_bytes())["problem"]
        for index, (t, vector) in enumerate(records):
            error = None
            try:
                cost = evaluate(graph, json.loads(vector))
            except ValueError as exc:
                cost, error = None, str(exc)
            events.append(dict(index=index, elapsed_s=t, solve_s=None if setup is None else t - setup,
                               cost=cost, error=error))
        if os.getenv("VALIDATOR"):
            reference = subprocess.check_output(
                [os.environ["VALIDATOR"], problem],
                input=b"".join(plan + b"\n" for _, plan in records),
            ).decode().splitlines()
            for event, value in zip(events, reference, strict=True):
                if event["cost"] != (None if value.startswith("INVALID ") else int(value)):
                    raise RuntimeError(f"Validator disagreement at event {event['index']}")
    write_json(out / "scores.json", events)
    checks = {}
    for multiple, limit in limits.items():
        for clock in ("solve_s", "elapsed_s"):
            key = f"{clock}_{multiple}x"
            best = checkpoint(events, clock, limit)
            checks[key] = best
            if best:
                (out / f"{key}.json").write_bytes(records[best["index"]][1] + b"\n")
    if traces.exists():
        with traces.open("rb") as f, gzip.open(out / "events.txt.gz", "wb", compresslevel=1) as g:
            shutil.copyfileobj(f, g)
        traces.unlink()
    return dict(callbacks=len(data), invalid=sum(e["cost"] is None for e in events),
                truncated=len(data) + int(returned is not None) - len(records), checkpoints=checks)


def execute(problem, out, arm, instance, seed, base):
    if arm != "native":
        raise ValueError("Segment results are archived only")
    limits = {m: base * m for m in ARMS[arm]}
    timeout = max(limits.values())
    out.mkdir(parents=True, exist_ok=False)
    digest = hashlib.sha256(BINARY.read_bytes()).hexdigest()
    if f"{digest}  .venv-cpu/bin/{BINARY.name}" not in (ROOT.parents[1] / ".venv-cpu/solvers.sha256").read_text().splitlines():
        raise ValueError("The installed contest binary has changed since setup")
    info = dict(binary_sha256=digest,
                instance=instance, seed=seed, arm=arm, budget_s=base, limit_s=timeout,
                host=socket.gethostname(), cpus=affinity(), job=os.getenv("SLURM_JOB_ID"),
                array=os.getenv("SLURM_ARRAY_JOB_ID"), task=os.getenv("SLURM_ARRAY_TASK_ID"),
                slurm_mem_mib=os.getenv("SLURM_MEM_PER_NODE"),
                node_mem_kib=int(Path("/proc/meminfo").read_text().split()[1]),
                cpu_model=next(l.split(":", 1)[1].strip() for l in
                               Path("/proc/cpuinfo").read_text().splitlines() if l.startswith("model name")))
    write_json(out / "launch.json", info)
    print(json.dumps(info), flush=True)
    env = dict(os.environ, IOPDDL_ENCODING=arm, IOPDDL_SEED=str(seed),
               IOPDDL_TRACE_OUT=str(out / "events.txt"))
    cmd = ["timeout", "--kill-after=15", str(timeout + 900), "/usr/bin/time",
           "-f", "%M", "-o", out / "rss_kib", BINARY, problem, str(timeout)]
    with (out / "solver.log").open("w") as log:
        origin = time.monotonic()
        env["IOPDDL_TRACE_ORIGIN"] = str(origin)
        result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        elapsed = time.monotonic() - origin
    rss_path = out / "rss_kib"
    rss = re.findall(r"^\d+$", rss_path.read_text(), re.M) if rss_path.exists() else []
    peak = int(rss[-1]) if rss else None
    text = (out / "solver.log").read_text(errors="replace")
    version = re.search(r"^OR_TOOLS (9\.12\.\d+)$", text, re.M)
    if not version or not re.search(r"^Starting CP-SAT solver v9\.12\.", text, re.M):
        raise RuntimeError(f"Expected OR-Tools 9.12 in {out}")
    info["ortools"] = version[1]
    start = re.search(r"^SOLVE_START_NS (\d+)", text, re.M)
    setup = int(start[1]) / 1e9 - origin if start else None
    params = re.search(r"^Parameters: (.*)", text, re.M)
    response = re.search(r"^RESULT (.*)$", text, re.M)
    native = json.loads(response[1]) if response else {}
    returned = native.pop("strategy", None)
    if returned is not None:
        write_json(out / "returned.json", returned)
    info.update(exit_code=result.returncode, elapsed_s=elapsed, setup_s=setup,
                peak_rss_kib=peak, over_32_gib=None if peak is None else peak > 32 * 1024**2,
                cgroup_peak_bytes=cgroup_peak(), parameters=params[1] if params else None,
                native=native, encoding_logged=f"ENCODING {arm}\n" in text)
    write_json(out / "process.json", info)
    info.update(score(problem, out, setup, elapsed, returned, limits))
    write_json(out / "result.json", info)
    print(json.dumps(info), flush=True)
    return info


def main():
    arm = sys.argv[1]
    instance, seed = trial(int(os.environ["SLURM_ARRAY_TASK_ID"]))
    out = OUTPUT / "runs" / arm / instance / str(seed)
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        problem = scratch / "problem.json"
        with problem.open("wb") as stream:
            subprocess.run(["zstd", "-qdc", BENCHMARKS / f"asplos-2025-iopddl-{instance}.json.zst"],
                           stdout=stream, check=True)
        result = execute(problem, out, arm, instance, seed, budget(instance))
        if result["exit_code"] or not result["native"] or not result["encoding_logged"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()

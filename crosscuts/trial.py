"""One independent native convergence run. Costs are always rescored on the exact graph."""

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
from tempfile import TemporaryDirectory
import time

from prepare import ROOT, PAIRS, SEEDS, VARIANTS, evaluate

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
ARMS = {"iopddl": (*VARIANTS, "none"), "xla": (*VARIANTS, "full")}
XLA = ROOT / "convergence_and_ablation_experiment/xla"
BINARY = {"iopddl": "iopddl", "xla": "jax-iopddl-contest"}
HASH = {
    "iopddl": "586d1c4fc634cbc3235d54c68ad6a74704204aeb8597ecd1fea2d706f72c3d4c",
}


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")
    tmp.replace(path)


def cores():
    selected = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        sysfs = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        key = tuple((sysfs / s).read_text().strip() for s in ("physical_package_id", "core_id"))
        selected.setdefault(key, cpu)
    if len(selected) < 8:
        raise RuntimeError("Need eight physical cores")
    cpus = list(selected.values())[:8]
    os.sched_setaffinity(0, cpus)
    return cpus


def mapping(solver, task):
    # Interleave the four graph pairs for each variant and seed.
    block, pair = divmod(task, 4)
    seed, variant = divmod(block, 4)
    return PAIRS[pair], ARMS[solver][variant], SEEDS[seed]


def candidates(out, solver):
    if solver == "xla":
        path = out / "events.txt"
        if path.exists():
            with path.open("rb") as stream:
                for line in stream:
                    if line.endswith(b"]\n"):
                        stamp, vector = line.split(b" ", 1)
                        yield float(stamp), json.loads(vector)
        return
    stamp = None
    with (out / "solver.log").open(errors="replace") as stream:
        for line in stream:
            m = re.match(r"^# Cost: \S+ .*? ([0-9.]+) s\b", line)
            if m:
                stamp = float(m[1])
            elif stamp is not None and line.startswith("["):
                try:
                    plan = json.loads(line)
                except json.JSONDecodeError:
                    plan = None
                yield stamp, plan
                stamp = None


def collect(out):
    meta = json.loads((out / "run.json").read_text())
    solver = meta["solver"]
    path = WORK / "inputs" / f"{meta['pair']}-{meta['variant']}.json"
    problem = json.loads(path.read_bytes())["problem"]
    events, best = [], None

    def record(stamp, vector, source):
        nonlocal best
        cost, error = None, None
        try:
            if vector is None:
                raise ValueError("Malformed vector")
            cost = evaluate(problem, vector)
        except (ValueError, IndexError, TypeError) as exc:
            error = str(exc)
        events.append(dict(elapsed_s=stamp, cost=cost, error=error, source=source))
        eligible = solver == "xla" or stamp <= meta["budget_s"]
        if eligible and cost is not None and (best is None or cost < best):
            save(out / "best.json", vector)
            best = cost
        return cost

    for stamp, vector in candidates(out, solver):
        record(stamp, vector, "incumbent")
    log = (out / "solver.log").read_text(errors="replace")
    if solver == "xla":
        version = re.search(r"^OR_TOOLS (9\.12\.\d+)$", log, re.M)
        if not version or not re.search(r"^Starting CP-SAT solver v9\.12\.", log, re.M):
            raise ValueError(f"Expected OR-Tools 9.12 in {out}")
        meta["ortools"] = version[1]
        start = re.search(r"^SOLVE_START_NS (\d+)", log, re.M)
        params = re.search(r"^Parameters: (.*)", log, re.M)
        if (
            not start
            or not params
            or not re.search(rf"\brandom_seed: {meta['seed']}\b", params[1])
            or "num_workers: 8" not in params[1]
            or "ENCODING native" not in log.splitlines()
        ):
            raise ValueError(f"Incorrect or missing native XLA parameters in {out}")
        meta["setup_s"] = int(start[1]) / 1e9 - meta["origin"]
        match = re.search(r"^RESULT (.*)$", log, re.M)
        if match:
            response = json.loads(match[1])
            meta["status"] = response["status"]
            if response.get("strategy") is not None:
                if not events:
                    raise ValueError(f"Missing incumbent trace in {out}")
                record(meta["wall_s"], response["strategy"], "return")
    elif (out / "solution.json").exists():
        response = json.loads((out / "solution.json").read_text())
        meta["status"] = response["status"]
        if response["status"] in ("feasible", "optimal"):
            if response["seed"] != meta["seed"] or response["num_forks"] != 8:
                raise ValueError("Incorrect IOPDDL parameters")
            cost = record(response["time_to_best_seconds"], response["strategies"], "solution")
            if cost != int(response["objective"]):
                raise ValueError("IOPDDL solution disagrees with the original integer model")
    if meta["exit_code"] or "status" not in meta:
        raise RuntimeError(f"Trial needs inspection: {out}")
    meta.update(events=sorted(events, key=lambda e: e["elapsed_s"]), best=best)
    save(out / "result.json", meta)
    for name in ("solver.log", "events.txt"):
        source = out / name
        if source.exists():
            with (
                source.open("rb") as src,
                gzip.open(out / (name + ".gz"), "wb", compresslevel=1) as dest,
            ):
                shutil.copyfileobj(src, dest)
            source.unlink()


def execute(solver, task):
    pair, variant, seed = mapping(solver, task)
    seconds = 600 if solver == "xla" else (120 if pair == "IR" else 60)
    model = WORK / "inputs" / f"{pair}-{variant}.json"
    manifest = json.loads((model.parent / f"{pair}.json").read_text())[variant]
    with model.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != manifest["sha256"]:
            raise ValueError("Input hash mismatch")
    binary = XLA / ".venv/bin" / BINARY[solver]
    digest = hashlib.sha256(binary.read_bytes()).hexdigest()
    checksums = (XLA / "build.sha256").read_text().splitlines()
    if f"{digest}  .venv/bin/{binary.name}" not in checksums:
        raise ValueError(f"Unexpected {solver} executable")
    out = WORK / "runs" / solver / pair / variant / str(seed)
    out.mkdir(parents=True, exist_ok=False)
    meta = dict(
        solver=solver,
        pair=pair,
        variant=variant,
        seed=seed,
        budget_s=seconds,
        cpus=cores(),
        host=socket.gethostname(),
        job=os.getenv("SLURM_JOB_ID"),
        task=task,
        binary_sha256=digest,
        model_sha256=manifest["sha256"],
    )
    save(out / "run.json", meta)
    with TemporaryDirectory() as tmp:
        env = dict(
            os.environ,
            OMP_NUM_THREADS="8",
            OMP_DYNAMIC="FALSE",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
        )
        cmd = [binary, model, str(seconds)]
        if solver == "xla":
            env.update(
                IOPDDL_ENCODING="native",
                IOPDDL_SEED=str(seed),
                IOPDDL_TRACE_OUT=str(out / "events.txt"),
            )
        else:
            env["XLA_AUTO_SHARDING_COST_MODEL"] = "legacy"
            cmd.extend(
                [
                    "-s",
                    str(seed),
                    "-m",
                    "node",
                    "-j",
                    "8",
                    "-t",
                    "12",
                    "--solution-out",
                    out / "solution.json",
                ]
            )
        with (out / "solver.log").open("wb") as stream:
            origin = time.monotonic()
            env["IOPDDL_TRACE_ORIGIN"] = str(origin)
            proc = subprocess.run(
                [
                    "timeout",
                    "--kill-after=15",
                    str(seconds + 180),
                    "/usr/bin/time",
                    "-f",
                    "%M",
                    "-o",
                    out / "rss",
                    *cmd,
                ],
                cwd=tmp,
                stdout=stream,
                stderr=subprocess.STDOUT,
                env=env,
                check=False,
            )
            wall = time.monotonic() - origin
    rss = re.findall(r"^\d+$", (out / "rss").read_text(), re.M)
    meta.update(
        wall_s=wall,
        origin=origin,
        exit_code=proc.returncode,
        peak_rss_kib=int(rss[-1]) if rss else None,
    )
    save(out / "run.json", meta)
    collect(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solver", choices=ARMS)
    parser.add_argument("task", type=int, choices=range(160), metavar="0..159")
    args = parser.parse_args()
    execute(args.solver, args.task)

#!/usr/bin/env python3
"""Export a mesh on an Ara CPU and run a single cold solver seed."""
import argparse
from pathlib import Path
import math
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import time

from experiment import (ARMS, BUDGETS, CHECKPOINTS, HERE, MESHES, SEEDS, SOLVERS,
                        cuda_setup, mesh_for, read, save, sha, trial_dir, validate)

ALLOCATORS = {"2": 49_373_249_536, "4": 15_235_809_280, "8": 15_235_809_280}


def hook_file(directory, problem=None, solution=None):
    """Make an executable hook for XLA's external solver protocol."""
    name = directory / "solver"
    if solution is None:
        script = f'cp -- "$1" {shlex.quote(str(problem))}\nexit 75\n'
    else:
        script = (
            f'cmp -- "$1" {shlex.quote(str(problem))}\n'
            'shift\nwhile [[ "$1" != --solution-out ]]; do shift; done\n'
            f'cp -- {shlex.quote(str(solution))} "$2"\n'
        )
    name.write_text("#!/usr/bin/env bash\nset -euo pipefail\n" + script)
    name.chmod(0o700)
    return name


def export(args):
    # This subprocess exits at the XLA solver boundary.
    from gemma import Workload
    import numpy as np

    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    args.directory.mkdir(parents=True)
    cuda_setup(args.mesh, args.directory, hook_file(args.directory, args.directory / "graph.json"),
               args.links, dump_hlo=not args.capture and args.links is None)
    if args.capture:
        os.environ.update({
            "XLA_AUTO_SHARDING_SOLVER": "ortools",
            "XLA_AUTO_SHARDING_CPSAT_WALL_TIME": "1",
            "XLA_AUTO_SHARDING_CPSAT_WORKERS": "8",
            "GEMMA_EXPERIMENT_REQUEST": str(args.directory / "request.pb"),
        })
    mesh = mesh_for(args.mesh, HERE / f"mesh-{args.mesh}.pbtxt", ALLOCATORS[args.mesh])
    if args.capture:
        expected = Path(os.environ["GEMMA_EXPECTED_PLUGIN"]).resolve()
        loaded = {Path(line.split()[-1]).resolve()
                  for line in Path("/proc/self/maps").read_text().splitlines()
                  if line.endswith("/xla_cuda_plugin.so")}
        if loaded != {expected}:
            raise RuntimeError(f"Capture plugin mismatch: {loaded}")
    work = Workload(args.checkpoint)
    np.savez(args.directory / "batch.npz", tokens=work.batch[0], targets=work.batch[1], mask=work.batch[2])
    work.compile(mesh)
    raise RuntimeError("XLA passed the expected export boundary")


def prepare(args):
    root = args.run / args.mesh
    root.mkdir(parents=True, exist_ok=True)
    original = root / "untied" / "wheel"
    for arm in ARMS:
        base = root / arm
        base.mkdir()
        links = None
        if arm == "exact":
            hlo, = (original / "hlo").glob("*before_auto_spmd_sharding.txt")
            links = base / "exact.links"
            subprocess.run([shutil.which("jax-iopddl-crosscuts"), str(original / "graph.json"),
                            str(hlo), str(links), "--mode", "exact"], check=True)
            with links.open("rb") as stream:
                assert stream.readline() == (original / "graph.json").read_bytes()
                if int(stream.readline()) <= 0:
                    raise RuntimeError("Expected exact crosscuts on this workload")
        for stage in ("wheel", "capture"):
            folder = base / stage
            cmd = [sys.executable, __file__, "export", "--mesh", args.mesh,
                   "--checkpoint", str(args.checkpoint), "--directory", str(folder)]
            if links:
                cmd.extend(["--links", str(links)])
            env = os.environ.copy()
            if stage == "capture":
                cmd.append("--capture")
                capture = args.request_tools / "capture"
                env["PYTHONPATH"] = str(capture) + os.pathsep + env.get("PYTHONPATH", "")
                env["GEMMA_EXPECTED_PLUGIN"] = str(capture / "jax_plugins/xla_cuda12/xla_cuda_plugin.so")
            with (base / f"{stage}.log").open("wb") as log:
                result = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
            expected = folder / ("request.pb" if stage == "capture" else "graph.json")
            if result.returncode == 0 or not expected.is_file() or expected.stat().st_size == 0:
                raise RuntimeError(f"Export failed. See {base / (stage + '.log')}")
        graph = base / "wheel/graph.json"
        request = base / "capture/request.pb"
        if sha(graph) != sha(request.with_suffix(".pb.json")):
            raise RuntimeError(f"Wheel and request-capture graphs differ for {base}")
        if sha(base / "wheel/batch.npz") != sha(base / "capture/batch.npz"):
            raise RuntimeError(f"Batch differs for {base}")
        document = read(graph)
        problem = document["problem"]
        if document["cost_model"]["objective_unit"] != "nanoseconds":
            raise RuntimeError("The archived calibrated prices were not loaded")
        if problem["usage_limit"] != BUDGETS[args.mesh] or set(problem["edges"]) != {"nodes", "costs"}:
            raise RuntimeError("Unexpected graph memory model")
        save(base / "inputs.json", {"graph": sha(graph), "request": sha(request),
                                    "probe": sha(args.request_tools / "gemma_request_probe"),
                                    "solver": sha(Path(shutil.which("iopddl"))),
                                    "batch": sha(base / "wheel/batch.npz"),
                                    "checkpoint_config": sha(args.checkpoint / "config.json"),
                                    "links": sha(links) if links else None})


def plan(out, label, chosen, score, peak, elapsed):
    dest = out / label
    dest.mkdir()
    save(dest / "solution.json", {"schema_version": 2, "status": "feasible",
                                  "strategies": chosen, "objective": str(score), "max_usage": peak})
    return {"objective_ns": score, "live_peak_bytes": peak, "publication_s": elapsed,
            "assignment_sha256": sha(dest / "solution.json")}


def iopddl(args, out, graph, problem):
    solver = Path(shutil.which("iopddl"))
    command = [str(solver), str(graph), "300", "-s", str(args.seed), "-j", "8",
               "-q", "--solution-out", "wheel-solution.json"]
    start = time.monotonic()
    with (out / "solve.log").open("wb") as log:
        proc = subprocess.run(command, cwd=out, stdout=log, stderr=subprocess.STDOUT)
    meta = {"exit_code": proc.returncode, "process_wall_s": time.monotonic() - start, "plans": {}}
    raw = out / "wheel-solution.json"
    if not raw.is_file():
        return {**meta, "status": "missing_output"}
    solution = read(raw)
    assert (solution["seed"], solution["num_forks"], solution["total_timeout_seconds"]) == (args.seed, 8, 300)
    meta.update({key: value for key, value in solution.items() if key != "strategies"})
    if solution["status"] == "feasible":
        score, peak = validate(problem, solution["strategies"])
        assert (score, peak) == (int(solution["objective"]), solution["max_usage"])
        match = re.search(r"^# Cost: .*? ([0-9.]+) s method=node hard_violations=0$",
                          (out / "solve.log").read_text(errors="replace"), re.MULTILINE)
        meta["first_feasible_s"] = float(match[1]) if match else None
        meta["plans"]["300"] = plan(out, "300", solution["strategies"], score, peak,
                                    solution["time_to_best_seconds"])
    return meta


def request(args, out, request_input, problem):
    probe = args.request_tools / "gemma_request_probe"
    start = time.monotonic()
    with (out / "solve.log").open("wb") as log:
        proc = subprocess.run([str(probe), str(request_input), str(args.seed), "3600"],
                              cwd=out, stdout=log, stderr=subprocess.STDOUT)
    meta = {"exit_code": proc.returncode, "process_wall_s": time.monotonic() - start,
            "first_feasible_s": None, "plans": {}}
    returned = out / "return.tsv"
    if returned.is_file():
        status, elapsed, bound, cp_wall = returned.read_text().split()
        meta.update(status=status, elapsed_seconds=float(elapsed), cp_wall_s=float(cp_wall),
                    solver_bound=float(bound) if math.isfinite(float(bound)) else None)
    else:
        meta["status"] = "interrupted"
    events, vectors = out / "events.tsv", out / "incumbents.bin"
    if not events.is_file() or not vectors.is_file():
        return meta

    # Check every complete publication against the original graph. Preserve the journal
    # after an interruption and retain only checkpoints whose time horizon was reached.
    size = len(problem["nodes"]["costs"])
    scorer = journal_scorer(problem)
    best = {}
    rejected = 0
    stamp_before_stop = 0.0
    with vectors.open("rb") as raw, events.open() as log:
        for index, line in enumerate(log):
            fields = line.split()
            if len(fields) != 4:
                break
            sequence, stamp, _, final = fields
            assert index == int(sequence)
            stamp = float(stamp)
            stamp_before_stop = max(stamp_before_stop, stamp)
            payload = raw.read(size)
            if len(payload) != size:
                break
            try:
                score, peak = scorer(payload)
            except ValueError:
                rejected += 1
                continue
            if final == "1":
                best["returned"] = (score, peak, stamp, payload)
                continue
            if meta["first_feasible_s"] is None:
                meta["first_feasible_s"] = stamp
            for label in CHECKPOINTS["request"]:
                if stamp <= label and (label not in best or score < best[label][0]):
                    best[label] = (score, peak, stamp, payload)
    meta["rejected_vectors"] = rejected
    for label, (score, peak, stamp, payload) in best.items():
        if isinstance(label, int) and not returned.is_file() and stamp_before_stop < label:
            continue
        chosen = list(payload)
        assert validate(problem, chosen) == (score, peak)
        meta["plans"][str(label)] = plan(out, str(label), chosen, score, peak, stamp)
    return meta


def journal_scorer(problem):
    import numpy as np

    def flatten(rows):
        offsets = np.cumsum([0, *map(len, rows[:-1])], dtype=np.int64)
        values = np.fromiter((value for row in rows for value in row), dtype=np.int64)
        return offsets, values

    nodes, edges = problem["nodes"], problem["edges"]
    domains = np.array(list(map(len, nodes["costs"])))
    ni, nc = flatten(nodes["costs"])
    ei, ec = flatten(edges["costs"])
    _, usage = flatten(nodes["usages"])
    start, end = np.asarray(nodes["intervals"], dtype=np.int64).T
    u, v = np.asarray(edges["nodes"], dtype=np.int64).T
    assert start.min() >= 0 and np.all(start <= end)
    assert sum(map(max, nodes["usages"])) < 2**53
    assert sum(max((c for c in row if c < 10**18), default=0)
               for row in nodes["costs"] + edges["costs"]) < 2**63
    length = int(end.max()) + 1

    def score(payload):
        x = np.frombuffer(payload, dtype=np.uint8).astype(np.int64)
        if np.any(x >= domains):
            raise ValueError("Strategy outside its domain")
        n = nc[ni + x]
        e = ec[ei + x[u] * domains[v] + x[v]]
        if n.max() >= 10**18 or e.max() >= 10**18:
            raise ValueError("Forbidden node or pair")
        used = usage[ni + x]
        delta = (np.bincount(start, weights=used, minlength=length)
                 - np.bincount(end, weights=used, minlength=length))
        peak = int(delta.cumsum().max())
        if peak > problem["usage_limit"]:
            raise ValueError("Exact memory cap exceeded")
        return int(n.sum()) + int(e.sum()), peak

    return score


def solve(args):
    base = args.run / args.mesh / args.arm
    graph, proto = base / "wheel/graph.json", base / "capture/request.pb"
    inputs = read(base / "inputs.json")
    assert sha(graph) == inputs["graph"] and sha(proto) == inputs["request"]
    assert sha(Path(shutil.which("iopddl"))) == inputs["solver"]
    assert sha(args.request_tools / "gemma_request_probe") == inputs["probe"]
    out = trial_dir(args.run, args.mesh, args.arm, args.solver, args.seed)
    out.mkdir(parents=True)
    problem = read(graph)["problem"]
    if args.solver == "iopddl":
        result = iopddl(args, out, graph, problem)
    else:
        result = request(args, out, proto, problem)
    result.update(host=socket.gethostname(), slurm_job_id=os.environ.get("SLURM_JOB_ID"))
    save(out / "solve.json", result)
    print(result, flush=True)
    if result["exit_code"] or result["status"] in ("missing_output", "interrupted"):
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "solve", "export"):
        sub = commands.add_parser(name)
        sub.add_argument("--mesh", choices=MESHES, required=True)
        if name != "export":
            sub.add_argument("--run", type=Path, required=True)
            sub.add_argument("--request-tools", type=Path, required=True)
        if name in ("prepare", "export"):
            sub.add_argument("--checkpoint", type=Path, required=True)
        if name == "solve":
            sub.add_argument("--arm", choices=ARMS, required=True)
            sub.add_argument("--solver", choices=SOLVERS, required=True)
            sub.add_argument("--seed", type=int, choices=SEEDS, required=True)
        if name == "export":
            sub.add_argument("--directory", type=Path, required=True)
            sub.add_argument("--links", type=Path)
            sub.add_argument("--capture", action="store_true")
    args = parser.parse_args()
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.resolve())
    {"prepare": prepare, "solve": solve, "export": export}[args.command](args)


if __name__ == "__main__":
    main()

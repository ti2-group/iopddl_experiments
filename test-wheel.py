"""Small checks for an installed CPU wheel, without Slurm or benchmarks."""

from importlib.metadata import distribution
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import _toulbar

from convergence_and_ablation_experiment import parse_ablation, parse_convergence
from lower_bounds.cp_sat import solve
from lower_bounds.run import evaluate

root = Path(__file__).resolve().parent
bin_dir = Path(sys.executable).parent
wheel = distribution("jax-iopddl")
assert wheel.version == "0.1.0rc11", wheel.version
installed = {wheel.locate_file(f).resolve() for f in wheel.files}

for path in (bin_dir / "iopddl", bin_dir / "jax-iopddl-contest", Path(_toulbar.__file__)):
    if path.resolve() not in installed:
        raise RuntimeError(f"{path} does not belong to the installed jax-iopddl wheel")
fixture = root / "convergence_and_ablation_experiment/xla/example.json"
problem = json.loads(fixture.read_text())["problem"]
subprocess.run([sys.executable, "-I", root / "lower_bounds/test_toulbar.py"], check=True)
subprocess.run([bin_dir / "jax-iopddl-contest", "--version"], check=True)
with tempfile.TemporaryDirectory() as temp:
    trace = Path(temp) / "trace"
    log = subprocess.check_output(
        [bin_dir / "jax-iopddl-contest", fixture, "5"], cwd=temp, text=True, timeout=30,
        env=dict(os.environ, IOPDDL_ENCODING="native", IOPDDL_SEED="43",
                 IOPDDL_TRACE_OUT=str(trace), IOPDDL_TRACE_ORIGIN=str(time.monotonic())),
    )
    result, = [json.loads(line[7:]) for line in log.splitlines() if line.startswith("RESULT ")]
    assert result["status"] == "OPTIMAL" and evaluate(problem, result["strategy"]) == 445
    assert trace.stat().st_size
    print("native", 445)
    for label, args in (
        ("node", ["-w", "nodes"]), ("global", ["-w", "global"]), ("bundle", ["-m", "bundle"])
    ):
        result_path = Path(temp) / f"{label}.json"
        log = subprocess.check_output(
            [bin_dir / "iopddl", fixture, "2", "-j", "1", "-t", "1", *args,
             "--solution-out", result_path], cwd=temp, text=True, timeout=20,
        )
        result = json.loads(result_path.read_text())
        assert f"method={label} " in log
        assert evaluate(problem, result["strategies"]) == int(result["objective"]) == 445
        print(label, result["objective"])

bounds = []
start = dict(strategies=result["strategies"], cost=445, solver_seed=1, workers=1)
assert solve(problem, start, lambda: 15, lambda lb, *_: bounds.append(lb), evaluate) == "OPTIMAL"
assert max(bounds) == 445
print("cp_sat", max(bounds))


# Exercise the exact parsers used by the paper. A larger graph prevents the
# small-problem exact solver from winning before a refinement has completed.
with tempfile.TemporaryDirectory() as temp:
    nodes = problem["nodes"]
    for key, value in (("costs", [0]), ("usages", [0]), ("intervals", [0, 1])):
        nodes[key].extend([value] * (2000 - len(nodes[key])))
    problem["usage_limit"] = 100000
    graph = Path(temp) / "trace.json"
    graph.write_text(json.dumps({"problem": problem}))
    folder = Path(temp) / "s43"
    folder.mkdir()
    for mode, suffix in (("nodes", ""), ("global", "_global")):
        path = folder / f"W{suffix}_solver.out"
        with path.open("w") as stream:
            subprocess.run(
                [bin_dir / "iopddl", graph, "3", "-j", "2", "-s", "43", "-t", "12",
                 "-w", mode, "--trace-greedy"], cwd=temp, stdout=stream, check=True, timeout=20,
            )
        trace = parse_convergence.read_all_results(temp, global_weights=bool(suffix))
        assert trace and min(float(r["cost"]) for r in trace) == 415
        passes = parse_ablation.parse_log_file(path)
        assert passes and all(r["before_greedy"] >= r["after_greedy"] >= 415 for r in passes)
    assert parse_ablation.read_all_results(temp)
    print("Both penalty traces and greedy measurements parsed")

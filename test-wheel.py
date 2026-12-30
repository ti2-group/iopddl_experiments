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

from lower_bounds.cp_sat import solve
from lower_bounds.run import evaluate

root = Path(__file__).resolve().parent
bin_dir = Path(sys.executable).parent
wheel = distribution("jax-iopddl")
assert wheel.version == "0.1.0rc10", wheel.version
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

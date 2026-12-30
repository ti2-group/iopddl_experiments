"""Small checks for an installed CPU wheel, without Slurm or benchmarks."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile

from lower_bounds.cp_sat import solve
from lower_bounds.run import evaluate

root = Path(__file__).resolve().parent
bin_dir = Path(sys.executable).parent
fixture = root / "convergence_and_ablation_experiment/xla/example.json"
problem = json.loads(fixture.read_text())["problem"]
subprocess.run([sys.executable, "-I", root / "lower_bounds/wheel/test_wheel.py"], check=True)
subprocess.run([bin_dir / "jax-iopddl-contest", "--version"], check=True)
with tempfile.TemporaryDirectory() as temp:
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

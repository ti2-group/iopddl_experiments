"""Run a matched CPU comparison in a fresh directory on Linux x86-64."""

import argparse
import gzip
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "lower_bounds"))
from check_plan import check

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("instance", choices=list("ABCDEFGHIJKLMNOPQRSTUVWXY"))
p.add_argument("--seed", type=int, default=1)
p.add_argument("--output", type=Path, default=Path("new-trials"))
p.add_argument("--seconds", type=int, help="override the paper budget for exploration")
args = p.parse_args()
if (platform.system(), platform.machine()) != ("Linux", "x86_64"):
    p.error("The released solver binary requires Linux x86-64.")
i = args.instance
settings = (root / "lagrange_baseline_experiment/instances.tsv").read_text().splitlines()
budgets = {name: (int(total), int(inner)) for name, total, inner in map(str.split, settings)}
total, inner = budgets[i]
if inner != 12:
    p.error(f"Unexpected initial timeout for {i}")
seconds = args.seconds if args.seconds is not None else total
if seconds < 5:
    p.error("Allow at least five seconds")
exe = root / ".venv-cpu/bin/iopddl"
if not exe.is_file():
    p.error("Install the published CPU wheel first with bash setup-wheel.sh")
subprocess.run(["sha256sum", "--quiet", "-c", ".venv-cpu/solvers.sha256"], cwd=root, check=True)
folder = (args.output / f"{i}-{args.seed}").resolve()
folder.mkdir(parents=True, exist_ok=False)
print("Trial logs", folder, flush=True)
with tempfile.TemporaryDirectory(dir=folder) as temp:
    graph = Path(temp) / f"asplos-2025-iopddl-{i}.json"
    source = root.parent / "benchmarks" / (graph.name + ".gz")
    with gzip.open(source, "rb") as src, graph.open("wb") as dst:
        shutil.copyfileobj(src, dst)
    for arm in ("node", "bundle"):
        output = folder / f"lagrange-{arm}.log"
        solution = output.with_suffix(".json")
        cmd = [
            exe,
            graph,
            str(seconds),
            "-j",
            "8",
            "-s",
            str(args.seed),
            "-t",
            str(inner),
            "-m",
            arm,
            "--solution-out",
            solution,
        ]
        with output.open("wb") as log:
            subprocess.run(cmd, cwd=temp, stdout=log, check=True)
        print("lagrange", arm, "integer cost", check(graph, solution), flush=True)

"""Common paths and case definitions for the Gemma experiment."""
import json
from pathlib import Path

MESHES = {"2": (2,), "4": (1, 4), "8": (2, 4)}
BUDGETS = {"2": 43 << 30, "4": 14 << 30, "8": 14 << 30}
GPU_BUDGETS = {**BUDGETS, "2": 51_527_024_640}
ARMS = ("untied", "exact")
SOLVERS = ("iopddl", "request")
CHECKPOINTS = {"iopddl": (300,), "request": (300, 1800, 3600)}
SEEDS = range(1, 11)
HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def case_iter():
    for mesh in MESHES:
        for arm in ARMS:
            for solver in SOLVERS:
                for seed in SEEDS:
                    yield mesh, arm, solver, seed


def trial_dir(run, mesh, arm, solver, seed):
    return run / mesh / arm / solver / str(seed)


def optimizer_for(mesh, arm="untied"):
    import jax_iopddl as io

    if not hasattr(io, "ShardingProblem"):
        raise RuntimeError("Install the matching jax-iopddl staged API wheel bundle")
    calibration = io.CostModel.load(HERE / f"cost-model-{mesh}.json")
    return io.Optimizer(cost_model=calibration, memory_budget=BUDGETS[mesh],
                        crosscuts="exact" if arm == "exact" else False, refine="never")

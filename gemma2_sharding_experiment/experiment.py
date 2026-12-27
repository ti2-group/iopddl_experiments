"""Common paths and case definitions for the Gemma experiment."""
import json
import os
import shutil
from pathlib import Path
from typing import NamedTuple

MESHES = {"2": (2,), "4": (1, 4), "8": (2, 4)}
BUDGETS = {"2": 43 << 30, "4": 14 << 30, "8": 14 << 30}
GPU_BUDGETS = {**BUDGETS, "1": 51_527_024_640, "2": 51_527_024_640}
ARMS = ("untied", "exact")
SOLVERS = ("iopddl", "cp_sat")
WORKLOADS = {
    "1": ("inference-short", "inference-long"),
    "2": ("sft", "inference-short", "inference-long"),
    "4": ("sft", "inference-short"),
    "8": ("sft", "inference-short", "inference-long"),
}
PROMPT_LENGTHS = {"inference-short": 512, "inference-long": 8160}
OUTPUT_TOKENS = 32
SEEDS = range(1, 11)
HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


class Case(NamedTuple):
    mesh: str
    workload: str
    arm: str
    solver: str
    seed: int


def checkpoints(workload, solver, *, mesh=None):
    if solver != "cp_sat":
        return (300,)
    if workload == "sft":
        return (300, 900, 1800, 3600) if mesh == "2" else (300, 1800, 3600)
    if mesh == "8":
        return (60, 120, 300, 900, 1800)
    return (300,)


def case_iter():
    for mesh in MESHES:
        for workload in WORKLOADS[mesh]:
            for arm in ARMS:
                for solver in SOLVERS:
                    for seed in SEEDS:
                        yield Case(mesh, workload, arm, solver, seed)


def workload_dir(run, mesh, workload):
    """Keep the original SFT run paths and separate inference exports by prompt."""
    base = run / mesh
    return base if workload == "sft" else base / workload


def trial_dir(run, mesh, arm, solver, seed, workload="sft"):
    return workload_dir(run, mesh, workload) / arm / solver / str(seed)


def optimizer_for(mesh, arm="untied"):
    import jax_iopddl as io

    if not hasattr(io, "ShardingProblem"):
        raise RuntimeError("Install the matching jax-iopddl staged API wheel bundle")
    calibration = io.CostModel.load(HERE / f"cost-model-{mesh}.json")
    return io.Optimizer(cost_model=calibration, memory_budget=BUDGETS[mesh],
                        crosscuts="exact" if arm == "exact" else False, refine="never")


def configure_runtime(mesh, *, replay=False, scheduler="default"):
    """Match the recorded CUDA runtime before JAX initializes a backend."""
    env = {"OMP_NUM_THREADS": "8", "OPENBLAS_NUM_THREADS": "1",
           "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
    if not replay:
        env.update(JAX_PLATFORMS="cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false")
    else:
        env.update(JAX_PLATFORMS="cuda", XLA_PYTHON_CLIENT_PREALLOCATE="true",
                   XLA_PYTHON_CLIENT_ALLOCATOR="bfc",
                   XLA_CLIENT_MEM_FRACTION="0.97" if mesh in ("1", "2") else "0.90")
    flags = []
    if not replay or mesh in ("4", "8"):
        # The cluster module exposes the toolkit used for offline exports and
        # V100 replays. With no module, JAX can discover the wheel toolkit.
        nvcc = shutil.which("nvcc")
        if nvcc:
            toolkit = Path(nvcc).parent.parent
            flags.append(f'--xla_gpu_cuda_data_dir="{toolkit}"')
        flags.append("--xla_gpu_enable_command_buffer=")
    if replay and mesh in ("4", "8"):
        # Match the NCCL settings used by the V100 GPU measurements.
        env.update(NCCL_CUMEM_ENABLE="0", NCCL_CUMEM_HOST_ENABLE="0",
                   NCCL_BUFFSIZE="1048576" if mesh == "4" else "262144",
                   NCCL_MAX_NCHANNELS="4" if mesh == "4" else "2")
    if mesh in ("4", "8"):
        flags.extend(("--xla_gpu_execution_terminate_timeout=120s",
                      "--xla_gpu_enable_nccl_comm_splitting=false"))
    if scheduler == "lhs":
        flags.append("--xla_gpu_enable_latency_hiding_scheduler=true")
    os.environ.pop("XLA_PYTHON_CLIENT_MEM_FRACTION", None)
    if flags or os.environ.get("XLA_FLAGS"):
        env["XLA_FLAGS"] = " ".join(filter(None, (os.environ.get("XLA_FLAGS"), *flags)))
    os.environ.update(env)
    return env | {key: os.environ[key] for key in ("CUDA_VISIBLE_DEVICES",) if key in os.environ}

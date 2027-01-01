"""Common paths and case definitions for the Gemma experiment."""
import json
import os
import shutil
import sys
from pathlib import Path
from typing import NamedTuple

MESHES = {"4": (1, 4), "8": (2, 4)}
BUDGETS = dict.fromkeys(MESHES, 14 << 30)
GPU_BUDGETS = {**BUDGETS, "1": 51_527_024_640}
ARMS = ("untied", "exact")
SOLVERS = ("iopddl", "cp_sat")
PROMPT_LENGTHS = {"inference-short": 512, "inference-medium": 2048, "inference-long": 8160}
WORKLOADS = {
    "1": tuple(PROMPT_LENGTHS),
    "4": ("sft", "inference-short", "inference-medium"),
    "8": ("sft", *PROMPT_LENGTHS),
}
ALL_WORKLOADS = WORKLOADS["8"]
OUTPUT_TOKENS = 32
SEEDS = range(1, 11)
CP_SAT_CHECKPOINTS = (300, 600, 900, 1800, 3600)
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
    return CP_SAT_CHECKPOINTS if solver == "cp_sat" else (300,)


def case_iter(*, arms=("exact",), seeds=SEEDS):
    for mesh in MESHES:
        for workload in WORKLOADS[mesh]:
            for arm in arms:
                for solver in SOLVERS:
                    for seed in seeds:
                        yield Case(mesh, workload, arm, solver, seed)


def workload_dir(run, mesh, workload):
    """Keep the original SFT run paths and separate inference exports by prompt."""
    base = run / mesh
    return base if workload == "sft" else base / workload


def trial_dir(run, mesh, arm, solver, seed, workload="sft"):
    return workload_dir(run, mesh, workload) / arm / solver / str(seed)


def price_path(mesh, workload):
    kind = "sft" if workload == "sft" else "inference"
    profile = os.environ.get("ALICE_PRICE_PROFILE", "campaign")
    if profile == "campaign":
        return HERE / "alice-prices" / f"{kind}-{mesh}.json"
    if profile not in ("volta", "volta-pinned", "volta-revised", "volta-mixed", "volta-preserved"):
        raise ValueError(f"Unknown ALICE_PRICE_PROFILE {profile!r}")
    expected = HERE / "calibration" / "volta" / "SHA256SUMS"
    if profile == "volta-revised":
        expected = expected.with_name("SHA256SUMS.revised")
    if profile == "volta-mixed":
        expected = expected.with_name("SHA256SUMS.mixed")
    if profile == "volta-preserved":
        expected = expected.with_name("SHA256SUMS.preserved")
    installed = Path(sys.prefix) / "alice-wheel-sha256.txt"
    def pjrt_hashes(path):
        return {line.split()[0] for line in path.read_text().splitlines()
                if "jax_cuda12_pjrt-" in line}

    if installed.exists() and pjrt_hashes(installed) != pjrt_hashes(expected):
        raise ValueError("The Volta profile needs the matching layout-cost wheel set. "
                         "Use a separate environment for the campaign release.")
    if mesh == "8" and workload == "inference-long":
        kind = workload
    if mesh == "8" and workload == "sft" and profile == "volta-pinned":
        kind = "sft-pinned"
    if mesh == "8" and workload == "sft" and profile == "volta-revised":
        kind = "sft-revised"
    if mesh == "8" and workload == "sft" and profile == "volta-mixed":
        kind = "sft-mixed"
    if mesh == "8" and workload == "sft" and profile == "volta-preserved":
        kind = "sft-preserved"
    return HERE / "calibration" / "volta" / f"{kind}-{mesh}.json"


def optimizer_for(mesh, arm="exact", *, workload="sft", model_path=None):
    import jax_iopddl as io

    if not hasattr(io, "ShardingProblem"):
        raise RuntimeError("Install the matching jax-iopddl staged API wheel bundle")
    calibration = io.CostModel.load(model_path or price_path(mesh, workload))
    return io.Optimizer(cost_model=calibration, memory_budget=BUDGETS[mesh],
                        crosscuts="exact" if arm == "exact" else False, refine="never")


def configure_runtime(mesh, *, replay=False):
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
    os.environ.pop("XLA_PYTHON_CLIENT_MEM_FRACTION", None)
    if flags or os.environ.get("XLA_FLAGS"):
        env["XLA_FLAGS"] = " ".join(filter(None, (os.environ.get("XLA_FLAGS"), *flags)))
    os.environ.update(env)
    return env | {key: os.environ[key] for key in ("CUDA_VISIBLE_DEVICES",) if key in os.environ}

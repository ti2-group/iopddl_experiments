"""Common paths, clock conventions, and graph validation for the experiment."""
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path

MESHES = {"2": (2,), "4": (1, 4), "8": (2, 4)}
BUDGETS = {"2": 43 << 30, "4": 14 << 30, "8": 14 << 30}
GPU_BUDGETS = {**BUDGETS, "2": 51_527_024_640}
ARMS = ("untied", "exact")
SOLVERS = ("iopddl", "request")
CHECKPOINTS = {"iopddl": (300,), "request": (300, 1800, 3600)}
SEEDS = range(1, 11)
INFINITY = 10**18
HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def case_iter():
    for mesh in MESHES:
        for arm in ARMS:
            for solver in SOLVERS:
                for seed in SEEDS:
                    yield mesh, arm, solver, seed


def trial_dir(run, mesh, arm, solver, seed):
    return run / mesh / arm / solver / str(seed)


def validate(problem, chosen):
    nodes, edges = problem["nodes"], problem["edges"]
    if len(chosen) != len(nodes["costs"]):
        raise ValueError("Unexpected vector length")
    score, delta = 0, defaultdict(int)
    for i, (options, usages, interval) in enumerate(
            zip(nodes["costs"], nodes["usages"], nodes["intervals"], strict=True)):
        k = chosen[i]
        if type(k) is not int or not 0 <= k < len(options) or options[k] >= INFINITY:
            raise ValueError(f"Forbidden strategy for node {i}")
        score += options[k]
        start, end = interval
        if start < end:
            delta[start] += usages[k]
            delta[end] -= usages[k]
    for (u, v), costs in zip(edges["nodes"], edges["costs"], strict=True):
        cost = costs[chosen[u] * len(nodes["costs"][v]) + chosen[v]]
        if cost >= INFINITY:
            raise ValueError(f"Forbidden strategy pair {u}, {v}")
        score += cost
    peak = live = 0
    for t in sorted(delta):
        live += delta[t]
        peak = max(peak, live)
    if peak > problem["usage_limit"]:
        raise ValueError(f"Exact memory cap exceeded: {peak}")
    return score, peak


def cuda_setup(mesh, dump, hook, crosscuts=None, *, dump_hlo=False):
    """Call before importing JAX."""
    os.environ.update({
        "XLA_AUTO_SHARDING_SOLVER": "iopddl",
        "XLA_IOPDDL_SOLVER_PATH": str(hook),
        "XLA_IOPDDL_DUMP_DIR": str(dump),
        "XLA_AUTO_SHARDING_MEMORY_BUDGET_BYTES": str(BUDGETS[mesh]),
        "JAX_ENABLE_COMPILATION_CACHE": "false",
    })
    for name in ("XLA_AUTO_SHARDING_CROSSCUT_FILE", "XLA_AUTO_SHARDING_NODE_COST_FILE",
                 "XLA_AUTO_SHARDING_ORTOOLS_WARM_START_SOLUTION", "XLA_IOPDDL_INITIAL_SOLUTION"):
        os.environ.pop(name, None)
    if crosscuts is not None:
        os.environ["XLA_AUTO_SHARDING_CROSSCUT_FILE"] = str(crosscuts)
    if dump_hlo:
        flags = os.environ.get("XLA_FLAGS", "")
        os.environ["XLA_FLAGS"] = flags + f' --xla_dump_to="{dump / "hlo"}" --xla_dump_hlo_as_text'


def mesh_for(mesh, target=None, allocator=None):
    import jax
    import numpy as np
    from jax.sharding import AxisType, Mesh

    shape = MESHES[mesh]
    if target is None:
        devices = jax.local_devices(backend="cuda")
    else:
        from jax._src import compiler
        from jax.experimental.topologies import get_topology_desc
        devices = get_topology_desc(platform="cuda", topology=f"1 x 1 x {mesh}",
                                    target_config=target.read_text()).devices
        # ExecutableBuildOptionsProto.device_memory_size is field 15.
        original = compiler.get_compile_options

        def varint(number):
            result = bytearray()
            while number >= 128:
                result.append((number & 127) | 128)
                number >>= 7
            result.append(number)
            return bytes(result)

        def get_compile_options(*args, **kwargs):
            options = original(*args, **kwargs)
            if options.num_partitions != int(mesh):
                return options
            limit = varint(15 << 3) + varint(allocator)
            encoded = options.SerializeAsString() + varint((3 << 3) | 2) + varint(len(limit)) + limit
            return type(options).ParseFromString(encoded)

        compiler.get_compile_options = get_compile_options
    if len(devices) != int(mesh):
        raise RuntimeError(f"Expected {mesh} CUDA devices, saw {len(devices)}")
    if len(shape) == 1 and target is None:
        return jax.make_mesh(shape, ("model",), devices=devices, axis_types=(AxisType.Auto,))
    names = ("model",) if len(shape) == 1 else ("interconnect", "model")
    return Mesh(np.array(devices, dtype=object).reshape(shape), names,
                axis_types=(AxisType.Auto,) * len(shape))

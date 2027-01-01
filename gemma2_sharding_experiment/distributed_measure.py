"""Measure resident Gemma inputs on a distributed device mesh."""

import math
import os
from pathlib import Path
import time

from experiment import OUTPUT_TOKENS
from gemma import load_weights
from verify_alice import references


def separate_progress():
    """Give the first NCCL proxy its own hardware thread when two are available."""
    cpus = sorted(os.sched_getaffinity(0))
    proxies = []
    for path in Path("/proc/self/task").iterdir():
        try:
            if (path / "comm").read_text().startswith("NCCL Progress"):
                proxies.append(int(path.name))
        except FileNotFoundError:
            continue
    proxies.sort()
    if len(cpus) != 2 or len(proxies) < 2:
        return False
    if not all(set(cpus).issubset(os.sched_getaffinity(pid)) for pid in proxies):
        return False
    os.sched_setaffinity(0, [cpus[0]])
    for index, pid in enumerate(proxies):
        os.sched_setaffinity(pid, [cpus[1 if index == 0 else 0]])
    return True


def measure(jax, multihost, executable, work, workload):
    import numpy as np

    def place(value, layout):
        data = np.asarray(value)
        return jax.make_array_from_callback(data.shape, layout, lambda index: data[index])

    def to_host(value):
        if value.is_fully_replicated:
            return np.asarray(jax.device_get(value.addressable_shards[0].data))
        return np.asarray(multihost.process_allgather(value))

    training = workload == "sft"
    warmups = 2 if training else 3
    layouts, _ = executable.input_shardings
    weights = load_weights(work.checkpoint, work.schema, layouts[0])
    if training:
        adapters = {
            name: (work.rng.standard_normal(a, dtype=np.float32) * a[0] ** -0.5,
                   np.zeros(b, np.float32))
            for name, (a, b) in work.shapes.items()
        }
        zeros = jax.tree.map(np.zeros_like, adapters)
        state = jax.tree.map(place, (adapters, zeros, zeros, np.int32(0)), layouts[1])
        inputs = weights, state, jax.tree.map(place, work.batch, layouts[2])
    else:
        inputs = weights, place(work.prompt, layouts[1])
    jax.block_until_ready(inputs)

    times, metrics = [], []
    generated = None
    affinity_applied = False
    for i in range(warmups + 5):
        result = state = None
        multihost.sync_global_devices(f"alice-request-{i}")
        start = time.perf_counter_ns()
        result = jax.block_until_ready(executable(*inputs))
        times.append(time.perf_counter_ns() - start)
        if i == 0:
            affinity_applied = separate_progress()
        if training:
            state, (loss, norm) = result
            loss, norm = float(to_host(loss)), float(to_host(norm))
            if not math.isfinite(loss) or not math.isfinite(norm) or norm <= 0:
                raise RuntimeError("Invalid training loss or gradient norm")
            metrics.append({"loss": loss, "gradient_norm": norm})
        else:
            tokens = to_host(result)
            if (tokens.shape != (1, OUTPUT_TOKENS) or not np.issubdtype(tokens.dtype, np.integer)
                    or np.any(tokens < 0) or np.any(tokens >= work.vocab_size)):
                raise RuntimeError("Invalid generated tokens")
            if not np.all(np.asarray(multihost.process_allgather(tokens)) == tokens):
                raise RuntimeError("Generated tokens differ across ranks")
            if generated is not None and not np.array_equal(tokens, generated):
                raise RuntimeError("Generated tokens differ across repetitions")
            generated = tokens

    metrics = {"warmup_ns": times[:warmups], "samples_ns": times[warmups:],
               "separate_nccl_progress": affinity_applied, "training_metrics": metrics}
    if training:
        updated, _, _, step = state
        changed_here = np.asarray([
            any(np.any(np.asarray(shard.data) != 0) for shard in b.addressable_shards)
            for _, b in updated.values()
        ])
        changed = int(np.asarray(multihost.process_allgather(changed_here)).any(axis=0).sum())
        if int(to_host(step)) != 1 or changed != 322:
            raise RuntimeError(f"SFT updated {changed} of 322 adapters")
        metrics["updated_b_matrices"] = changed
    else:
        generated = generated[0].tolist()
        reference = references()[workload]["generated_ids"]
        matches = [a == b for a, b in zip(generated, reference, strict=True)]
        metrics.update(generated_ids=generated, a6000_matching_positions=sum(matches),
                       a6000_first_mismatch=next((i for i, v in enumerate(matches, 1)
                                                  if not v), None))
    return metrics

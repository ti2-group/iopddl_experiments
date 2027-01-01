"""Rebind a frozen assignment after replicated reshape canonicalization."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

from jax_iopddl import Assignment
from jax_iopddl.staged import validate_assignment


INFINITY = 10**18
DOMAIN_FIELDS = (
    "instruction_names", "opcodes", "strategy_names",
    "strategy_input_shardings",
)


def graph(directory):
    raw = (directory / "problem.json").read_bytes()
    manifest = json.loads((directory / "manifest.json").read_bytes())
    if manifest["graph_sha256"] != sha256(raw).hexdigest():
        raise ValueError(f"Graph digest mismatch in {directory}")
    return json.loads(raw), manifest


def edge_rows(problem):
    result = {}
    for pair, row in zip(problem["edges"]["nodes"], problem["edges"]["costs"], strict=True):
        result.setdefault(tuple(pair), []).append(row)
    return result


def map_strategies(old_doc, revised_doc, strategies):
    old_ref = old_doc["reference_plan"]
    ref = revised_doc["reference_plan"]
    if any(old_ref[field] != ref[field] for field in DOMAIN_FIELDS):
        raise ValueError("Strategy domains or node indices changed")
    old_nodes = old_doc["problem"]["nodes"]["costs"]
    revised_problem = revised_doc["problem"]
    revised_nodes = revised_problem["nodes"]["costs"]
    if list(map(len, old_nodes)) != list(map(len, revised_nodes)):
        raise ValueError("Strategy domains changed")
    old_edges = edge_rows(old_doc["problem"])
    new_edges = edge_rows(revised_problem)

    chosen = list(strategies)
    remaps = {}
    for dot, opcode in enumerate(ref["opcodes"]):
        if opcode != "dot":
            continue
        required = ref["strategy_input_shardings"][dot][chosen[dot]]
        if "allreduce" in required.split(" src=", 1)[0]:
            continue
        for match in re.finditer(r"src=(\d+):\[\{replicated\}\]", required):
            reshape = int(match[1])
            if ref["opcodes"][reshape] != "reshape":
                continue
            left, right = sorted((reshape, dot))
            pair = (left, right)
            size = len(revised_nodes[right])
            index = chosen[left] * size + chosen[right]
            old_rows = old_edges.get(pair, ())
            new_rows = new_edges.get(pair, ())
            if len(old_rows) != 1 or len(new_rows) != 1:
                continue
            if old_rows[0][index] >= INFINITY or new_rows[0][index] < INFINITY:
                continue
            alternatives = [
                i for i, layout in enumerate(ref["strategy_names"][reshape])
                if layout == "{replicated}"
            ]
            if len(alternatives) != 1:
                raise ValueError(f"Expected a unique replicated strategy for reshape node {reshape}")
            replicated = alternatives[0]
            replacement = (
                replicated * size + chosen[dot] if reshape == left
                else chosen[dot] * size + replicated
            )
            if new_rows[0][replacement] >= INFINITY:
                raise ValueError(f"Replicated canonicalization is infeasible at node {reshape}")
            remaps[reshape] = replicated

    for node, idx in remaps.items():
        chosen[node] = idx
    return tuple(chosen), remaps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original_problem", type=Path)
    parser.add_argument("revised_problem", type=Path)
    parser.add_argument("assignment", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(args.output)
    old_doc, old_manifest = graph(args.original_problem)
    new_doc, new_manifest = graph(args.revised_problem)
    assignment = Assignment.load(args.assignment)
    if old_manifest["graph_sha256"] != assignment.graph_sha256:
        raise ValueError("The assignment belongs to another graph")
    mesh = tuple(new_manifest["mesh"])
    if mesh != assignment.mesh or tuple(old_manifest["mesh"]) != mesh:
        raise ValueError("The mesh differs between graphs")
    if validate_assignment(old_doc["problem"], assignment.strategies) != (
        assignment.objective, assignment.live_peak_bytes,
    ):
        raise ValueError("Frozen plan score or memory differs from the original graph")
    strategies, changes = map_strategies(old_doc, new_doc, assignment.strategies)
    try:
        objective, peak = validate_assignment(new_doc["problem"], strategies)
    except ValueError as exc:
        raise ValueError(f"Revised constraints rejected the mapped layout: {exc}") from exc
    revised = Assignment(
        strategies=strategies,
        graph_sha256=new_manifest["graph_sha256"],
        objective=objective,
        live_peak_bytes=peak,
        mesh=mesh,
        crosscuts=new_manifest["crosscuts"],
        objective_offset=new_manifest.get("objective_offset"),
    )
    revised.save(args.output)
    print(json.dumps({
        "changed_reshape_nodes": len(changes),
        "old_raw_ns": assignment.objective,
        "new_raw_ns": objective,
        "old_live_peak_bytes": assignment.live_peak_bytes,
        "new_live_peak_bytes": peak,
    }))


if __name__ == "__main__":
    main()

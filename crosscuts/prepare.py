"""Reconstruct the five graphs for each of the four Crosscut pairs."""

from collections import defaultdict, deque
import gzip
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lower_bounds"))
from run import evaluate, read_problem, starting_plan
from cp_sat import followers, INFINITE_COST

PAIRS = ("CM", "DN", "EO", "IR")
VARIANTS = ("node", "both", "oracle")
SEEDS = (1, 43, 1457, 789, 2468, 3579, 9876, 5432, 6543, 8765)
CONFIG = json.loads((ROOT / "lower_bounds/config.json").read_text())

# Additional feasible solutions for S10. Convergence trials always start cold.
with gzip.open(ROOT / "crosscuts/results/plans.json.gz") as stream:
    PLANS = json.load(stream)


def edges(problem):
    e = problem["edges"]
    result = dict(zip(map(tuple, e["nodes"]), e["costs"], strict=True))
    if len(result) != len(e["nodes"]):
        raise ValueError("Duplicate directed edges")
    return result


def equality(size):
    return [0 if i == j else INFINITE_COST for i in range(size) for j in range(size)]


def components(cuts):
    neighbours = defaultdict(list)
    for a, b in cuts:
        neighbours[a].append(b)
        neighbours[b].append(a)
    seen = set()
    for root in sorted(neighbours):
        if root in seen:
            continue
        group = [root]
        seen.add(root)
        for node in group:
            for peer in neighbours[node]:
                if peer not in seen:
                    seen.add(peer)
                    group.append(peer)
        yield sorted(group)


def original_ids(costs, base):
    """Undo pruning in N and R by enforcing arc consistency on native relations."""
    domains = [[i for i, c in enumerate(row) if c < INFINITE_COST] for row in costs]
    supports = defaultdict(list)
    for (a, b), table in base.items():
        if max(table) < INFINITE_COST:
            continue
        left = [set() for _ in costs[a]]
        right = [set() for _ in costs[b]]
        for k, cost in enumerate(table):
            if cost < INFINITE_COST:
                i, j = divmod(k, len(right))
                left[i].add(j)
                right[j].add(i)
        supports[a].append((b, right))
        supports[b].append((a, left))
    queue = deque(supports)
    while queue:
        a = queue.popleft()
        for b, allowed in supports[a]:
            kept = [j for j in domains[b] if not allowed[j].isdisjoint(domains[a])]
            if kept != domains[b]:
                domains[b] = kept
                queue.append(b)
    return domains


def split(tied, free):
    """Preserve native constraints, including any implied by the full ties."""
    nodes, ref = tied["nodes"], free["nodes"]
    costs = nodes["costs"]
    if nodes["intervals"] != ref["intervals"] or tied["usage_limit"] != free["usage_limit"]:
        raise ValueError("Pair has different schedules or capacities")
    native = edges(free)
    cuts, base = {}, {}
    for (a, b), table in edges(tied).items():
        if (
            (a, b) not in native
            and len(costs[a]) == len(costs[b])
            and table == equality(len(costs[a]))
        ):
            cuts[a, b] = table
        else:
            base[a, b] = table
    groups = list(components(cuts))
    membership = {n: g[0] for g in groups for n in g}
    if len(base) != len(native):
        if nodes != ref or not base.keys() <= native.keys():
            raise ValueError("Unexpected graph difference")
        for a, b in native.keys() - base.keys():
            table = native[a, b]
            width = len(costs[a])
            if (
                a not in membership
                or membership[a] != membership.get(b)
                or width != len(costs[b])
                or set(table) - {0, INFINITE_COST}
                or any(table[:: width + 1])
            ):
                raise ValueError("Extra edge is not implied by the ties")
        base = native
    ids = original_ids(costs, base) if nodes != ref else [list(range(len(row))) for row in costs]
    for key in ("costs", "usages"):
        for i, domain in enumerate(ids):
            if [nodes[key][i][j] for j in domain] != ref[key][i]:
                raise ValueError(f"{key} mismatch at {i}")
    for (a, b), table in base.items():
        expected = [table[i * len(costs[b]) + j] for i in ids[a] for j in ids[b]]
        if (a, b) in native:
            actual = native[a, b]
        else:
            actual = [
                native[b, a][j * len(ids[a]) + i]
                for i in range(len(ids[a]))
                for j in range(len(ids[b]))
            ]
        if expected != actual:
            raise ValueError(f"Native costs differ at {a}, {b}")
    return base, cuts, groups, membership, ids


def signatures(costs, base, membership):
    """Match incident tables by direction and the peer's original Crosscut group."""
    adjacent = defaultdict(list)
    unmatched = set()
    for (a, b), table in base.items():
        if not any(0 < v < 10**17 for v in table):
            continue
        for node, peer, direction in ((a, b, "out"), (b, a, "in")):
            if node in membership:
                if peer in membership:
                    adjacent[node].append((direction, membership[peer], tuple(table)))
                else:
                    unmatched.add(node)
    return {
        i: i if i in unmatched else (tuple(costs[i]), tuple(sorted(adjacent[i])))
        for i in membership
    }


def partition(groups, signature, costs):
    ties = {}
    for group in groups:
        subgroups = defaultdict(list)
        for node in group:
            subgroups[signature[node]].append(node)
        for leader, *peers in subgroups.values():
            for node in peers:
                ties[leader, node] = equality(len(costs[leader]))
    return ties


def prepare(pair, benchmarks, dest):
    tied, free = [read_problem(benchmarks, i, CONFIG["inputs"][i]["sha256"]) for i in pair]
    base, cuts, groups, membership, ids = split(tied, free)
    costs = tied["nodes"]["costs"]
    full = starting_plan(pair[0], CONFIG)["strategies"]
    plan = starting_plan(pair[1], CONFIG)["strategies"]
    oracle = [domain[s] for domain, s in zip(ids, plan, strict=True)]
    profiles = signatures(costs, base, membership)
    # A sorted star for each subgroup keeps exactly the matching nodes tied.
    variants = dict(
        full=cuts,
        none={},
        node=partition(groups, list(map(tuple, costs)), costs),
        both=partition(groups, profiles, costs),
        oracle=dict(sorted(partition(groups, oracle, costs).items())),
    )
    dest.mkdir(parents=True, exist_ok=True)
    stats = {}
    for name, ties in variants.items():
        graph = dict(base)
        for edge, table in ties.items():
            if edge in base:
                table = [max(x, y) for x, y in zip(base[edge], table, strict=True)]
            graph[edge] = table
        problem = dict(
            tied, name=f"{pair}-{name}", edges=dict(nodes=list(graph), costs=list(graph.values()))
        )
        if evaluate(problem, full) != CONFIG["inputs"][pair[0]]["cost"]:
            raise ValueError("Full plan not preserved")
        if (
            name in ("oracle", "none")
            and evaluate(problem, oracle) != CONFIG["inputs"][pair[1]]["cost"]
        ):
            raise ValueError("Unrestricted reference plan not preserved")
        saved = PLANS.get(f"{pair}-{name}")
        if saved:
            x = saved["strategies"]
            original = [domain.index(s) for domain, s in zip(ids, x, strict=True)]
            if evaluate(problem, x) != saved["cost"] or evaluate(free, original) != saved["cost"]:
                raise ValueError(f"Incorrect S10 plan for {pair}-{name}")
            print(f"{pair}-{name} verified feasible cost {saved['cost']}", flush=True)
        choices = [len(costs[i]) for i in set(followers(costs, graph.items())) if len(costs[i]) > 1]
        path = dest / f"{pair}-{name}.json"
        data = json.dumps({"problem": problem}, separators=(",", ":")).encode()
        digest = hashlib.sha256(data).hexdigest()
        stats[name] = dict(ties=len(ties), groups=len(choices), slots=sum(choices), sha256=digest)
        print(pair, name, stats[name], flush=True)
        path.write_bytes(data)
    (dest / f"{pair}.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmarks", type=Path)
    parser.add_argument("pairs", nargs="*", default=PAIRS)
    args = parser.parse_args()
    for pair in args.pairs:
        if pair not in PAIRS:
            parser.error(f"Unknown pair {pair}")
        prepare(pair, args.benchmarks, ROOT / "crosscuts/work/inputs")

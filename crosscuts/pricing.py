"""Fixed memory prices for the D/N and I/R node-match relaxations in S10."""

from itertools import accumulate

from prepare import evaluate
from cp_sat import INFINITE_COST, followers, merge_costs

SCALE = 1 << 48
# (interval between consecutive distinct endpoints, numerator over SCALE)
NODE_PRICES = {
    "DN": [(5162, 567033679094646), (5506, 82625065)],
    "IR": [(5630, 70368744313954), (5637, 622282829373000)],
}


def solver_for(pair, variant):
    return "toulbar" if variant == "node" and pair in NODE_PRICES else "cp_sat"


def price_and_merge(p, plan, prices):
    """Round charges per original node before folding equality components."""

    nodes, edges, limit = p["nodes"], p["edges"], p["usage_limit"]
    times = sorted({t for ab in nodes["intervals"] for t in ab})
    rank = {t: j for j, t in enumerate(times)}
    w = [0] * (len(times) - 1)
    for t, weight in prices:
        if not 0 <= t < len(w) or type(weight) is not int or weight <= 0 or w[t]:
            raise ValueError("Invalid memory price")
        w[t] = weight
    prefix = list(accumulate(w, initial=0))
    correction = limit * sum(w) // SCALE
    priced = []
    cost = evaluate(p, plan)
    for row, amounts, (a, b), strategy in zip(
        nodes["costs"], nodes["usages"], nodes["intervals"], plan, strict=True
    ):
        mass = prefix[rank[b]] - prefix[rank[a]]
        priced.append(
            [min(INFINITE_COST, c + u * mass // SCALE) for c, u in zip(row, amounts, strict=True)]
        )
        cost += amounts[strategy] * mass // SCALE
    tables = list(zip(edges["nodes"], edges["costs"], strict=True))
    root = followers(priced, tables)
    unary, pairs = merge_costs(priced, tables, root)
    index = {u: j for j, u in enumerate(unary)}
    reduced_plan = [plan[u] for u in unary]
    if plan != [reduced_plan[index[u]] for u in root]:
        raise ArithmeticError("Invalid original-node plan")
    # Memory is entirely priced. The dummy interval has zero usage.
    graph = dict(
        nodes=dict(
            costs=list(unary.values()),
            usages=[[0] * len(c) for c in unary.values()],
            intervals=[[0, 1]] * len(unary),
        ),
        edges=dict(nodes=[[index[u], index[v]] for u, v in pairs], costs=list(pairs.values())),
        usage_limit=1,
    )
    if evaluate(graph, reduced_plan) != cost:
        raise ArithmeticError("Folding changed priced cost")
    return graph, reduced_plan, cost, correction


def solve(problem, pair, plan, seed, remaining, emit):
    import _toulbar

    graph, hint, cap, correction = price_and_merge(problem, plan, NODE_PRICES[pair])
    # All charges are already in the unary costs. Disable native pricing.
    settings = dict(mode="vac", hard_rows=[], prices=[], seed=seed)
    start = dict(strategies=hint, cost=cap, toulbar=settings)

    def bound(inner, source, sweep):
        # ceil(integer dual - exact constant) = dual - floor(constant).
        emit(inner - correction, source, sweep)

    return _toulbar.solve(graph, start, remaining, bound)

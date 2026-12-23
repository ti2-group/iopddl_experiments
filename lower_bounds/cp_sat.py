"""Exact integer CP-SAT formulation. Indices in the model refer to proto variables."""
from collections import defaultdict
import math

from ortools.sat.python import cp_model

INFINITE_COST = 10**18


def followers(node_costs, edges):
    """Share one choice across each component of equality edges."""
    parents = list(range(len(node_costs)))

    def find(node):
        while parents[node] != node:
            parents[node] = parents[parents[node]]
            node = parents[node]
        return node

    for (u, v), costs in edges:
        size = len(node_costs[u])
        if u != v and size == len(node_costs[v]) and all(
            cost == (0 if row == col else INFINITE_COST)
            for index, cost in enumerate(costs)
            for row, col in (divmod(index, size),)
        ):
            a, b = sorted((find(u), find(v)))
            parents[b] = a
    return [find(i) for i in range(len(parents))]


def combine_cost(left, right):
    if left >= INFINITE_COST or right >= INFINITE_COST:
        return INFINITE_COST
    return left + right


def merge_costs(node_costs, edges, roots):
    """Fold self-edges into node costs and sum parallel edges in a common orientation."""
    merged_nodes = {}
    merged_edges = {}
    for root, costs in zip(roots, node_costs, strict=True):
        combined = merged_nodes.setdefault(root, [0] * len(costs))
        for index, cost in enumerate(costs):
            combined[index] = combine_cost(combined[index], cost)
    for (u, v), costs in edges:
        a, b = roots[u], roots[v]
        columns = len(node_costs[v])
        if len(costs) != len(node_costs[u]) * columns:
            raise ValueError(f"Edge {u}, {v} has an unexpected number of costs")
        if a == b:
            for index in range(columns):
                values = merged_nodes[a]
                values[index] = combine_cost(values[index], costs[index * (columns + 1)])
        else:
            if a > b:
                # Reversing an edge transposes its cost matrix.
                costs = [costs[i + columns * j] for i in range(columns)
                         for j in range(len(node_costs[u]))]
                a, b = b, a
            if (a, b) not in merged_edges:
                merged_edges[a, b] = list(costs)
            else:
                merged_edges[a, b] = [
                    combine_cost(left, right)
                    for left, right in zip(merged_edges[a, b], costs, strict=True)
                ]
    return merged_nodes, merged_edges


class Model:
    """Build sparse integer rows without retaining millions of Python variable objects."""

    def __init__(self):
        self.cp = cp_model.CpModel()
        self.proto = self.cp.Proto()
        self.proto.objective.scaling_factor = 1
        self.offset = 0

    def variable(self, upper=1, cost=0):
        index = len(self.proto.variables)
        self.proto.variables.add().domain.extend((0, upper))
        if cost:
            self.proto.objective.vars.append(index)
            self.proto.objective.coeffs.append(cost)
        return index

    def row(self, terms, lower, upper):
        row = self.proto.constraints.add().linear
        row.domain.extend((lower, upper))
        for index, coefficient in terms:
            row.vars.append(index)
            row.coeffs.append(coefficient)


def add_edge(model, left, right, costs):
    """sum_q y[p,q] = x[left,p] and sum_p y[p,q] = x[right,q]."""
    if min(costs) == max(costs) < INFINITE_COST:
        model.offset += costs[0]
        return

    rows = [[] for _ in left]
    columns = [[] for _ in right]
    for p, x in enumerate(left):
        if x is None:
            continue
        for q, z in enumerate(right):
            cost = costs[p * len(right) + q]
            if z is None or cost >= INFINITE_COST:
                continue
            pair = model.variable(cost=cost)
            rows[p].append(pair)
            columns[q].append(pair)

    for choices, marginal in ((left, rows), (right, columns)):
        for choice, pairs in zip(choices, marginal, strict=True):
            if choice is not None:
                model.row([(choice, -1)] + [(y, 1) for y in pairs], 0, 0)


def cover(start, end):
    """Disjoint segment tree nodes covering [start, end) in leaf coordinates."""
    while start < end:
        if start % 2:
            yield start
            start += 1
        if end % 2:
            end -= 1
            yield end
        start //= 2
        end //= 2


def add_memory(model, choices, usage, intervals, limit):
    """A path to a leaf counts each live node once. All quantities are bytes."""
    points = sorted({t for a, b in intervals if a < b for t in (a, b)})
    if len(points) < 2:
        return
    first_leaf = 1 << (len(points) - 2).bit_length()
    leaf = {t: first_leaf + i for i, t in enumerate(points)}
    local = defaultdict(lambda: defaultdict(int))
    for options, amounts, (a, b) in zip(choices, usage, intervals, strict=True):
        if a >= b:
            continue
        for segment in cover(leaf[a], leaf[b]):
            for x, amount in zip(options, amounts, strict=True):
                if x is not None and amount:
                    local[segment][x] += amount

    # Only occupied segments need a variable. Each prefix dominates the
    # local usage plus its closest occupied ancestor and is bounded by limit.
    prefix = {}
    for segment, coefficients in sorted(local.items()):
        parent = segment // 2
        while parent and parent not in prefix:
            parent //= 2
        prefix[segment] = model.variable(upper=limit)
        terms = list(coefficients.items()) + [(prefix[segment], -1)]
        if parent:
            terms.append((prefix[parent], 1))
        model.row(terms, cp_model.INT_MIN, 0)


def build(problem):
    nodes = problem["nodes"]
    costs, usage, intervals = nodes["costs"], nodes["usages"], nodes["intervals"]
    edges = list(zip(problem["edges"]["nodes"], problem["edges"]["costs"], strict=True))
    limit = problem.get("usage_limit")
    # Merge nodes forced to choose the same strategy, preserving each
    # original lifetime. Parallel edges add, self-edges use the diagonal.
    root = followers(costs, edges)
    unary, pairwise = merge_costs(costs, edges, root)
    model = Model()
    x = {}
    for node, row in unary.items():
        x[node] = [model.variable(cost=c) if c < INFINITE_COST else None for c in row]
        model.row([(v, 1) for v in x[node] if v is not None], 1, 1)
    for i, j in sorted(pairwise):
        add_edge(model, x[i], x[j], pairwise.pop((i, j)))
    choices = [x[r] for r in root]
    if limit is not None:
        add_memory(model, choices, usage, intervals, limit)
    return model, choices


def add_hint(proto, choices, plan):
    selected = {}
    for row, strategy in zip(choices, plan, strict=True):
        if row[strategy] is None:
            raise ValueError("Hint selects an excluded strategy")
        for i, index in enumerate(row):
            if index is not None:
                value = int(i == strategy)
                if selected.setdefault(index, value) != value:
                    raise ValueError("Hint violates follower equality")
    proto.solution_hint.vars.extend(selected)
    proto.solution_hint.values.extend(selected.values())


def solve(problem, start, remaining, emit, evaluate):
    """Minimize the integer objective, reporting only certified lower bounds."""
    model, choices = build(problem)
    add_hint(model.proto, choices, start["strategies"])
    offset = model.offset
    model.proto.objective.domain.extend([0, start["cost"] - offset])
    error = model.cp.validate()
    if error:
        raise ValueError(error)

    solver = cp_model.CpSolver()
    solver.parameters.num_workers = start["workers"]
    solver.parameters.random_seed = start["solver_seed"]
    solver.parameters.absolute_gap_limit = 0
    solver.parameters.relative_gap_limit = 0

    def on_bound(value):
        # The callback uses doubles. Avoid ambiguous integers and round down.
        if math.isfinite(value) and abs(value) < 2**53:
            emit(math.floor(value) + offset, "cp_sat")

    solver.best_bound_callback = on_bound
    budget = remaining() - 3
    if budget <= 0:
        return "TIME_LIMIT"
    solver.parameters.max_time_in_seconds = budget
    status = solver.solve(model.cp)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE, cp_model.UNKNOWN):
        raise RuntimeError(solver.response_stats())

    response = solver.response_proto
    lower = response.inner_objective_lower_bound + offset
    emit(lower, "response")
    if status != cp_model.UNKNOWN:
        plan = [next(j for j, v in enumerate(row) if v is not None and response.solution[v])
                for row in choices]
        cost = evaluate(problem, plan)
        if lower > cost or (status == cp_model.OPTIMAL and lower != cost):
            raise ArithmeticError("Inconsistent original objective and CP-SAT dual")
    return "OPTIMAL" if status == cp_model.OPTIMAL else "TIME_LIMIT"

"""Check the rc10 solver JSON against the original integer costs and memory cap."""

import argparse
import json
from pathlib import Path

from run import evaluate


def check(problem_path, solution_path):
    solution = json.loads(solution_path.read_bytes())
    problem = json.loads(problem_path.read_bytes())["problem"]
    cost = evaluate(problem, solution["strategies"])
    if cost != int(solution["objective"]):
        raise ValueError(f"Reported objective differs from evaluated cost {cost}")
    return cost


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("problem", type=Path)
    parser.add_argument("solution", type=Path)
    args = parser.parse_args()
    print("Feasible. Integer cost", check(args.problem, args.solution))

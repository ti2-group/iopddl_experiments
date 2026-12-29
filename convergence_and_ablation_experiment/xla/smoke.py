"""Check traces, half-open intervals, alias sums and parameter propagation."""
import itertools
import json
import os
import tempfile
from pathlib import Path
from run import OUTPUT, CONTEST, execute, write_json


def exact(p):
    nodes, edges = p["nodes"], p["edges"]
    domains = [range(len(row)) for row in nodes["costs"]]
    starts = {a for a, _ in nodes["intervals"]}
    costs = []
    for plan in itertools.product(*domains):
        peak = max(sum(nodes["usages"][i][plan[i]]
                       for i, (a, b) in enumerate(nodes["intervals"]) if a <= t < b)
                   for t in starts)
        if peak <= p["usage_limit"]:
            cost = sum(row[choice] for row, choice in zip(nodes["costs"], plan))
            for (a, b), row in zip(edges["nodes"], edges["costs"]):
                cost += row[plan[a] * len(domains[b]) + plan[b]]
            costs.append(cost)
    return min(costs)


def main():
    os.environ["IOPDDL_CONVERGENCE_CROSSCHECK"] = "1"
    folder = OUTPUT / "smoke" / os.environ.get("SLURM_JOB_ID", str(os.getpid()))
    folder.mkdir(parents=True)
    doc = json.loads((CONTEST / "src/lens/example.json").read_text())
    p = doc["problem"]
    assert exact(p) == 445
    for name in ("example", "alias"):
        if name == "alias":
            p["name"] = "alias"
            p["nodes"]["intervals"].extend([[50, 120], [70, 70], [120, 151]])
            p["nodes"]["usages"].extend([[0, 10, 0], [1000], [25]])
            p["nodes"]["costs"].extend([[5, 0, 9], [1], [1]])
            p["edges"]["nodes"].append([2, 5])
            p["edges"]["costs"].append([0 if i == j else 10**18 for i in range(3) for j in range(3)])
        expected = exact(p)
        problem = folder / f"{name}.json"
        write_json(problem, doc)
        for arm, seed in (("native", 43), ("segment", 1457)):
            with tempfile.TemporaryDirectory() as scratch:
                r = execute(problem, folder / name / arm, arm, name, seed, 5, Path(scratch))
            assert r["native"]["status"] == "OPTIMAL" and r["encoding_logged"]
            assert r["callbacks"] > 0 and not r["invalid"] and r["peak_rss_kib"]
            assert all(e and e["cost"] == expected for e in r["checkpoints"].values())
            assert f"random_seed: {seed}" in r["parameters"]
            assert "num_workers: 8" in r["parameters"]
    print("Both encodings passed", flush=True)


if __name__ == "__main__":
    main()

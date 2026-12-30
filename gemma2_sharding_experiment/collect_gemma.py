"""Combine analyze.py CSV outputs using the extended CP-SAT schedule."""

import argparse
from pathlib import Path

import pandas as pd

p = argparse.ArgumentParser(description=__doc__)
for name in ("sft", "inference", "extended_sft2", "extended_inference8"):
    p.add_argument(name, type=Path)
p.add_argument("--replay-sft", type=Path, required=True)
p.add_argument("--replay-inference", type=Path, required=True)
p.add_argument("--out", type=Path, default=Path("gemma-results/gemma.csv"))
args = p.parse_args()
args.out.parent.mkdir(parents=True, exist_ok=True)
frames = []
for name in ("sft", "inference", "extended_sft2", "extended_inference8"):
    d = pd.read_csv(getattr(args, name), dtype=str)
    d = d[
        d.solve_status.notna() & (d.solve_status != "pending") & (d.checkpoint != "returned")
    ].copy()
    if name in ("sft", "inference"):
        # Match the replay to the exact original solve, never to a later seed rerun.
        path = args.replay_sft if name == "sft" else args.replay_inference
        replay = pd.read_csv(path, dtype=str).set_index("artifacts", drop=False)
        ids = d.loc[d.devices == "2", "artifacts"]
        assert (
            replay.loc[ids, "assignment_sha256"].tolist()
            == d.loc[d.devices == "2", "assignment_sha256"].tolist()
        )
        assert replay.loc[ids, "replay_status"].eq("measured").all()
        cols = list(d.columns[d.columns.get_loc("replay_status") :])
        d.loc[d.devices == "2", cols] = replay.loc[ids, cols].to_numpy()
    if name == "inference":
        d = d[~((d.solver == "cp_sat") & (d.devices == "8"))].copy()
    if name == "extended_sft2":
        # This extension has no corresponding GPU timings. Report separately.
        d.drop(columns=["artifacts", "solve_host", "solve_job_id", "replay_job_id"]).to_csv(
            args.out.with_name("gemma-sft2-extended.csv"), index=False
        )
        continue
    d["campaign"] = name
    frames.append(d)
rows = pd.concat(frames, ignore_index=True)
key = ["devices", "workload", "crosscuts", "solver", "seed", "checkpoint"]
assert not rows.duplicated(key).any()
assert len(rows[rows.checkpoint == "300"]) == 320
# Keep measurements and identifiers, omit filesystem and account metadata.
rows.sort_values(key).drop(
    columns=["artifacts", "solve_host", "solve_job_id", "replay_job_id"]
).to_csv(args.out, index=False)

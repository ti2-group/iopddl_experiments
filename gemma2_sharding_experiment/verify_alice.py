#!/usr/bin/env python3
"""Verify the frozen prompt JSON files against the A6000 reference metadata."""

import hashlib

from experiment import HERE, OUTPUT_TOKENS, PROMPT_LENGTHS, read


def references():
    data = read(HERE / "a6000-completions.json")
    if data["output_tokens"] != OUTPUT_TOKENS or set(data["workloads"]) != set(PROMPT_LENGTHS):
        raise ValueError("Reference metadata does not match the Alice workload definitions")
    for workload, length in PROMPT_LENGTHS.items():
        row = data["workloads"][workload]
        path = HERE / f"prompt-{length}.json"
        ids = read(path)
        if (len(ids) != length or row["prompt_tokens"] != length
                or hashlib.sha256(path.read_bytes()).hexdigest() != row["prompt_fixture_sha256"]):
            raise ValueError(f"{path.name} differs from the reference prompt")
        if len(row["generated_ids"]) != OUTPUT_TOKENS:
            raise ValueError(f"{workload} has an incomplete reference completion")
    return data["workloads"]


if __name__ == "__main__":
    for workload, row in references().items():
        print(workload, row["prompt_tokens"], row["prompt_fixture_sha256"])

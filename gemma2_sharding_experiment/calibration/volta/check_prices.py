"""Reconstruct the inference price snapshots and verify the measured kernel table."""
from pathlib import Path
import json
from statistics import median

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / "alice-prices"
PREFIX = "XLA_AUTO_SHARDING_"


def load(path):
    return json.loads(path.read_bytes())


def inference(mesh, *, long_prompt=False):
    data = load(BASE / f"inference-{mesh}.json")
    prices = data["compiler_prices"]
    table = PREFIX + "DECODE_TABLE"
    prices[table] = [list(item) for item in sorted(
        (dict(prices[table]) | load(HERE / "kernel-ns.json")).items()
    )]
    throughput_time_scale = .915 if long_prompt else .87
    local_scale = .85 if long_prompt else .57
    prices[PREFIX + "MEMORY_BANDWIDTH_BYTES_PER_SECOND"] = 650e9 if long_prompt else 790e9
    for key, value in prices.items():
        if key.endswith("DOT_THROUGHPUT_TABLE"):
            for sample in value:
                sample[-1] /= throughput_time_scale
        elif key.endswith(("FLOPS_PER_SECOND", "OPS_PER_SECOND")):
            prices[key] /= throughput_time_scale
        elif key.endswith(("_ALPHA", "_BETA")):
            if mesh == 4:
                value[0] *= local_scale
            elif len(value) > 1:
                value[1] *= local_scale
    if mesh == 8:
        prices[PREFIX + "PRICE_RESHAPE_CHAINS"] = 1
        prices[PREFIX + "PRICE_PARTIAL_ROUTES"] = 1
    if long_prompt:
        prices[PREFIX + "NODE_COMMUNICATION_COST_SCALE"] = 1.2
        prices[PREFIX + "RESHARDING_COST_SCALE"] = .7
        # Keep the original measured bandwidth slope and anchor startup at
        # 64 KiB of input per rank in the synchronized eight-rank sweep.
        prices[PREFIX + "FLAT_ALL_GATHER_ALPHA"] = [139271.4155718273]
    return data


def main():
    timings = load(HERE / "kernel-samples-ns.json")
    assert len(timings) == 86
    assert all(len(v) == 8 and min(v) > 0 for v in timings.values())
    assert {k: round(median(v)) for k, v in timings.items()} == load(HERE / "kernel-ns.json")
    for n in (4, 8):
        assert inference(n) == load(HERE / f"inference-{n}.json")
    assert inference(8, long_prompt=True) == load(HERE / "inference-long-8.json")
    assert load(BASE / "sft-4.json") == load(HERE / "sft-4.json")
    sft = load(BASE / "sft-8.json")
    sft["compiler_prices"][PREFIX + "PRICE_PARTIAL_ROUTES"] = 1
    split = dict(sft, compiler_prices=dict(sft["compiler_prices"]))
    split["compiler_prices"][PREFIX + "SPLIT_KN_RHS_NS_PER_BYTE"] = .05
    split["compiler_prices"][PREFIX + "RESHARDING_COST_SCALE"] = 1.6
    assert split == load(HERE / "sft-8.json")
    sft["compiler_prices"][PREFIX + "PIN_CONTRACTION_INPUTS"] = 1
    assert sft == load(HERE / "sft-pinned-8.json")
    for group, seconds in (("FLAT", 1.4785), ("HOST", 2.568)):
        key = PREFIX + f"SHARED_K_{group}_NS_PER_BYTE"
        split["compiler_prices"][key] = seconds * 1e9 / 46 / (4608 * 36864 * 2)
    network = load(BASE / "inference-8.json")["compiler_prices"]
    for field in ("ALPHA", "BETA"):
        key = PREFIX + "FLAT_ALL_TO_ALL_" + field
        split["compiler_prices"][key] = [network[key][0] / 1.6]
    assert split == load(HERE / "sft-revised-8.json")
    prices = split["compiler_prices"]
    prices[PREFIX + "SPLIT_KN_RHS_NS_PER_BYTE"] = .04
    prices[PREFIX + "RESHARDING_COST_SCALE"] = 1.5
    for field in ("ALPHA", "BETA"):
        key = PREFIX + "FLAT_ALL_TO_ALL_" + field
        prices[key] = [prices[key][0] * 1.6 / 1.5]
    rate = prices[PREFIX + "SHARED_K_HOST_NS_PER_BYTE"] - .04 / 2
    prices[PREFIX + "MIXED_K_HOST_NS_PER_BYTE"] = rate
    prices[PREFIX + "MIXED_K_REPLICATED_NS_PER_BYTE"] = rate / 2
    assert split == load(HERE / "sft-mixed-8.json")
    prices[PREFIX + "PRESERVE_SHARED_K"] = 1
    assert split == load(HERE / "sft-preserved-8.json")
    print("Verified 86 kernel measurements and all nine model snapshots")


if __name__ == "__main__":
    main()

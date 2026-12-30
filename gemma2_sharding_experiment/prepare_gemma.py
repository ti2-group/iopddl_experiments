# /// script
# requires-python = "==3.12.*"
# dependencies = [
#   "bitsandbytes==0.50.2", "torch==2.14.0", "transformers==5.22.2",
#   "numpy==2.3.5", "ml-dtypes==0.7.0", "safetensors==0.8.0",
#   "huggingface-hub==2.5.0",
# ]
# ///
"""Prepare the frozen Gemma checkpoint or verify it with Python alone."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

REPO = "google/gemma-2-27b"
REVISION = "938270f5272feb02779b55c2bb2fffdd0f53ff0c"
INDEX = "model.safetensors.index.json"
HERE = Path(__file__).resolve().parent
# Original index after sorting JSON keys. The original exporter iterated over sets.
INDEX_DIGEST = "adfffdf13497397590c39a75c4b7d2d05a593ffb1c39965632550a979d92c3d7"


def canonical(value):
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()


def check(dest):
    failures = []
    for line in (HERE / "checkpoint.sha256").read_text().splitlines():
        expected, name = line.split()
        path = dest / name
        if name == INDEX:
            digest = hashlib.sha256(canonical(json.loads(path.read_bytes()))).hexdigest()
            expected = INDEX_DIGEST
        else:
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != expected:
            failures.append(name)
    if failures:
        raise SystemExit("Checkpoint mismatches: " + ", ".join(failures))
    print("Verified config, index contents and 24 shards.")


def write_json(path, value):
    partial = path.with_suffix(path.suffix + ".partial")
    partial.write_text(json.dumps(value, indent=2) + "\n")
    partial.replace(path)


def valid_shard(path, schema):
    if not path.is_file():
        return False
    from safetensors import safe_open

    with safe_open(path, framework="numpy") as shard:
        return set(shard.keys()) == schema.keys() and all(
            shard.get_slice(name).get_dtype() == dtype
            and tuple(shard.get_slice(name).get_shape()) == shape
            for name, (dtype, shape) in schema.items()
        )


def quantized(name, shape):
    return len(shape) == 2 and name != "model.embed_tokens.weight"


def make_schema(keys, shapes, int8):
    schema = {}
    for name in sorted(keys):
        shape = shapes[name]
        if int8 and quantized(name, shape):
            prefix = name.removesuffix("weight")
            schema[name] = ("I8", shape)
            schema[prefix + "SCB"] = ("F32", (shape[0],))
            schema[prefix + "weight_format"] = ("U8", ())
        else:
            schema[name] = ("BF16", shape)
    return schema


def convert_shard(path, target, keys, shapes, schema, int8):
    import ml_dtypes
    import numpy as np
    from safetensors.numpy import save_file

    tensors = {}
    if int8:
        import torch
        from bitsandbytes.nn import Int8Params

    from safetensors import safe_open

    with safe_open(path, framework="numpy") as shard:
        if set(shard.keys()) != keys:
            raise ValueError(f"Unexpected tensor names in {path.name}")
        for name in sorted(keys):
            info = shard.get_slice(name)
            if info.get_dtype() != "F32" or tuple(info.get_shape()) != shapes[name]:
                raise ValueError(f"Unexpected source dtype or shape for {name}")
            data = shard.get_tensor(name)
            if int8 and quantized(name, shapes[name]):
                # Int8Params uses the same FP16 conversion and CUDA weight
                # quantization as Transformers' bitsandbytes loader.
                param = Int8Params(
                    torch.from_numpy(data), requires_grad=False, has_fp16_weights=False
                ).to("cuda:0")
                prefix = name.removesuffix("weight")
                tensors[name] = param.detach().cpu().numpy()
                tensors[prefix + "SCB"] = param.SCB.detach().cpu().numpy()
                tensors[prefix + "weight_format"] = np.asarray(0, dtype=np.uint8)
                del param
            else:
                tensors[name] = np.asarray(data, dtype=ml_dtypes.bfloat16)
    partial = target.with_suffix(".safetensors.partial")
    save_file(tensors, partial, metadata={"format": "pt"})
    if not valid_shard(partial, schema):
        raise ValueError(f"Invalid converted output for {path.name}")
    partial.replace(target)


def prepare(dest):
    import numpy as np
    import torch
    from gemma import parameter_shapes
    from huggingface_hub import hf_hub_download
    from transformers import BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise SystemExit("Conversion requires a CUDA GPU.")
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.iterdir()):
        marker = dest / "source-revision"
        if not marker.exists() or marker.read_text() != REVISION:
            raise SystemExit("Use an empty destination or resume a matching conversion.")
    (dest / "source-revision").write_text(REVISION)

    with tempfile.TemporaryDirectory(dir=dest) as stage:

        def fetch(name):
            return Path(hf_hub_download(REPO, name, revision=REVISION, local_dir=stage))

        config = json.loads(fetch("config.json").read_bytes())
        index = json.loads(fetch(INDEX).read_bytes())
        shapes = parameter_shapes(config)
        if set(index["weight_map"]) != shapes.keys():
            raise ValueError("Unexpected parameter names")
        by_file = {}
        for key, name in index["weight_map"].items():
            if Path(name).name != name or not name.endswith(".safetensors"):
                raise ValueError(name)
            by_file.setdefault(name, set()).add(key)
        schemas = {name: make_schema(keys, shapes, True) for name, keys in by_file.items()}
        index["weight_map"] = {key: name for name, schema in schemas.items() for key in schema}
        widths = {"BF16": 2, "I8": 1, "F32": 4, "U8": 1}
        index["metadata"]["total_size"] = sum(
            np.prod(shape, dtype=np.int64).item() * widths[dtype]
            for schema in schemas.values()
            for dtype, shape in schema.values()
        )
        if hashlib.sha256(canonical(index)).hexdigest() != INDEX_DIGEST:
            raise ValueError("Unexpected shard layout")
        for name, keys in sorted(by_file.items()):
            target = dest / name
            if valid_shard(target, schemas[name]):
                continue
            print("Converting", name, flush=True)
            source = fetch(name)
            convert_shard(source, target, keys, shapes, schemas[name], True)
            source.unlink()

    config["torch_dtype"] = config["dtype"] = "bfloat16"
    config["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True).to_dict()
    write_json(dest / "config.json", config)
    (dest / INDEX).write_bytes(canonical(index))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--check", action="store_true", help="Verify existing files only")
    args = parser.parse_args()
    if not args.check:
        prepare(args.destination.resolve())
    check(args.destination)

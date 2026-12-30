"""Download, unpack and verify Google's IOPDDL benchmarks beside the checkout."""

import gzip
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

ROOT = Path(__file__).resolve().parent
DEST = ROOT.parent / "benchmarks"
REVISION = "8a61c4359c5a330a04c8ef1780402cc254d28f29"
URL = f"https://github.com/google/iopddl/archive/{REVISION}.zip"


def verify(path, expected):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"Checksum mismatch for {path}. Existing files were left intact.")


def download(names, stage):
    print(f"Downloading Google IOPDDL benchmarks ({REVISION[:7]})...", flush=True)
    archive = stage / "inputs.zip"
    with urlopen(URL, timeout=120) as response, archive.open("wb") as target:
        shutil.copyfileobj(response, target)
    with ZipFile(archive) as source:
        for name in names:
            member = f"iopddl-{REVISION}/benchmarks/{name}"
            with source.open(member) as data, (stage / name).open("wb") as target:
                shutil.copyfileobj(data, target)


def main():
    inputs = json.loads((ROOT / "lower_bounds/config.json").read_text())["inputs"]
    graphs = {f"asplos-2025-iopddl-{i}.json": row["sha256"] for i, row in inputs.items()}
    DEST.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DEST) as tmp:
        stage = Path(tmp)
        missing = [name + ".gz" for name in graphs if not (DEST / (name + ".gz")).exists()]
        if missing:
            download(missing, stage)
        outputs = list(missing)
        for name, digest in graphs.items():
            compressed = name + ".gz"
            source = (stage if compressed in missing else DEST) / compressed
            if (DEST / name).exists():
                verify(DEST / name, digest)
                verify(source, digest)
            else:
                with gzip.open(source, "rb") as data, (stage / name).open("wb") as target:
                    shutil.copyfileobj(data, target, length=1024 * 1024)
                verify(stage / name, digest)
                outputs.append(name)

        # Only publish verified files and never replace an existing path.
        for name in outputs:
            (DEST / name).hardlink_to(stage / name)
    print(f"Verified {len(graphs)} benchmarks in {DEST} ({len(outputs)} new files).")


if __name__ == "__main__":
    try:
        main()
    except (OSError, EOFError, BadZipFile, ValueError, KeyError) as error:
        sys.exit(f"Benchmark setup failed: {error}")

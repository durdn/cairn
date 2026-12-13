"""Identify the engine and inputs used by a local refit."""

from pathlib import Path
import argparse
import json
import hashlib
import numpy as np
from zap.study.recovery.runner import DEFAULT, fingerprint, sha
from zap.native import VERSIONS

HERE = Path(__file__).parent
SOURCE = HERE.parent / "results/recovery"


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def identify(dest, check=None, count=5):
    dest.mkdir(exist_ok=True, parents=True)
    fingerprint(DEFAULT, dest)
    reference = json.loads((SOURCE / "run.json").read_text())
    if (
        json.loads((dest / "engine.json").read_text())
        != json.loads((SOURCE / "engine.json").read_text())
        or reference["versions"] != VERSIONS
        or any(sha(DEFAULT / k) != v for k, v in reference["model"].items())
    ):
        raise ValueError(
            "Runtime differs from the recorded Inkling and tokenizer. Use the matching model."
        )
    if not check:
        return
    manifest = dict(
        engine=sha(dest / "engine.json"),
        files={},
        sources={
            p.name: sha(p)
            for p in sorted(HERE.iterdir())
            if p.suffix in (".py", ".sh", ".json")
        },
    )
    for folder, seed in [
        ("features", 993047),
        ("contrast", 2170523),
        ("evidence", 914577),
        ("pin", 619201),
    ]:
        if folder == "evidence" and check == "cosine":
            continue
        if folder == "pin" and check != "reference":
            continue
        for i in range(4 if folder == "pin" else count):
            batch = dest / folder / f"batch{i:03d}.npz"
            req = batch.with_suffix(".requests.npy")
            with np.load(batch, allow_pickle=False) as data:
                if (
                    int(data["seed"]) != seed
                    or np.load(req, mmap_mode="r").shape != (len(data["y"]), 80)
                    or set(data["group"] // 100) != {i}
                ):
                    raise ValueError(f"Mismatched activation shard {batch}")
            for f in (batch, req):
                manifest["files"][str(f.relative_to(dest))] = digest(f)
    (dest / f"{check}.inputs.json").write_text(json.dumps(manifest, indent=2))
    print("Verified", len(manifest["files"]) // 2, "activation and request pairs.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("--check")
    p.add_argument("--count", type=int, default=5)
    a = p.parse_args()
    identify(a.directory, a.check, a.count)

"""Verify the pinned publisher snapshot and enable Inkling context copy locally."""
import argparse
import hashlib
import json
import os
import sys
import sysconfig
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = json.loads(Path(__file__).with_name("runtime.json").read_text())
RUNTIME = Path(os.environ["INKLING_RUNTIME"])
MODEL = RUNTIME / "models/Inkling-2-Mini"


def check(path, expected):
    print("Checking", path.name, flush=True)
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise SystemExit(f"SHA-256 mismatch for {path}. Check the pinned revision.")


def prepare():
    if not (RUNTIME / ".zap-runtime-v1").is_file() or not Path(sys.prefix).samefile(RUNTIME / "current"):
        raise SystemExit("Use scripts/install.sh in a dedicated runtime.")
    versions = json.loads((ROOT / "zap/study/results/recovery/run.json").read_text())["versions"]
    for name, expected in versions.items():
        if version(name) != expected:
            raise SystemExit(f"Expected {name} {expected}, found {version(name)}")
    candidate = RUNTIME / "candidates" / ("v" + SPEC["version"])
    candidate.mkdir(parents=True, exist_ok=True)
    site = candidate / "site"
    packages = Path(sysconfig.get_path("purelib"))
    if not site.exists():
        site.symlink_to(packages, target_is_directory=True)
    if not site.samefile(packages):
        raise SystemExit("Unexpected oMLX installation")
    loader = site / "omlx/speculative/dflash/__init__.py"
    if hashlib.sha256(loader.read_bytes()).hexdigest() != SPEC["installed_loader_sha256"]:
        check(loader, SPEC["stock_loader_sha256"])
        anchor = '    if getattr(language_model, "model_type", None) == "qwen4_moe_text":\n'
        addition = "    if inkling2_target:\n        drafter.context_copy = True\n"
        # Replace the file atomically, even if a package cache uses hard links.
        temp = loader.with_suffix(".zap-new")
        temp.write_text(loader.read_text().replace(anchor, addition + anchor, 1))
        check(temp, SPEC["installed_loader_sha256"])
        temp.replace(loader)
    check(loader, SPEC["installed_loader_sha256"])
    (candidate / "receipt.json").write_text(json.dumps(SPEC, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, help="Existing publisher snapshot to link")
    args = parser.parse_args()
    prepare()
    for name, digest in SPEC["adapters"].items():
        check(ROOT / name, digest)
    MODEL.parent.mkdir(exist_ok=True)
    if args.model:
        source = args.model.expanduser().resolve(strict=True)
        if MODEL.is_symlink() or MODEL.exists():
            if not MODEL.samefile(source):
                raise SystemExit("A different model is already installed. Use a new runtime.")
        else:
            MODEL.symlink_to(source, target_is_directory=True)
    elif not MODEL.is_symlink() and any(not (MODEL / name).is_file() for name in SPEC["files"]):
        from huggingface_hub import snapshot_download

        snapshot_download(repo_id=SPEC["publisher"], revision=SPEC["revision"],
                          allow_patterns=list(SPEC["files"]), local_dir=MODEL)
    for name, digest in SPEC["files"].items():
        check(MODEL / name, digest)


if __name__ == "__main__":
    main()

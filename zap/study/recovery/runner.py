"""Offline runs for a frozen local Inkling. Each stage owns a separate process."""

from pathlib import Path
import argparse
import json
import os
import socket
import random
from hashlib import sha256, file_digest
import sys
from importlib.metadata import version
import mlx.core as mx
from zap.study.field import rollout
from zap.native import Native, VERSIONS
from zap.memory_head import install
from .lessons import stalled

HERE = Path(__file__).resolve().parent
RUNTIME = Path(
    os.environ.get(
        "INKLING_RUNTIME",
        Path.home() / "Library/Application Support/Zap",
    )
)
DEFAULT = RUNTIME / "models/Inkling-2-Mini"


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def fingerprint(model, out):
    # Hash the actual checkpoint once per live experiment. Keep local paths out of the export.
    path = out / "engine.json"
    weights = sorted(model.glob("*.safetensors"))
    if not weights:
        raise ValueError("No native model weights")
    stat = {p.name: [p.stat().st_size, p.stat().st_mtime_ns] for p in weights}
    stamp = out / ".weights-stat.json"
    if stamp.exists() and path.exists() and json.loads(stamp.read_text()) == stat:
        return
    hashes = {}
    for p in weights:
        with p.open("rb") as src:
            hashes[p.name] = file_digest(src, "sha256").hexdigest()
    import omlx

    loader = Path(omlx.__file__).parent / "speculative/dflash/__init__.py"
    info = dict(
        weights=hashes,
        loader=sha(loader),
        numpy=version("numpy"),
        python=sys.version.split()[0],
    )
    if path.exists() and json.loads(path.read_text()) != info:
        raise ValueError("Changed engine or checkpoint")
    path.write_text(json.dumps(info, indent=2) + "\n")
    stamp.write_text(json.dumps(stat) + "\n")


def configure(args):
    cfg = json.loads(args.config.read_text())
    for name in (
        "days",
        "scale",
        "train_per_kind",
        "test_per_kind",
        "epochs",
        "rank",
        "output",
    ):
        if type(cfg[name]) is not int or cfg[name] < 1:
            raise ValueError(name)
    if (
        cfg["output"] > 32768
        or len({cfg[k] for k in ["train_seed", "test_seed", "calendar_seed"]}) != 3
    ):
        raise ValueError("budget or split")
    args.out.mkdir(parents=True, exist_ok=True)
    signature = dict(
        config=cfg,
        model={
            k: sha(args.model / k)
            for k in [
                "config.json",
                "model.safetensors.index.json",
                "tokenizer.json",
                "chat_template.jinja",
            ]
        },
        prior=sha(args.prior),
        versions=VERSIONS,
    )
    path = args.out / "run.json"
    if path.exists() and json.loads(path.read_text()) != signature:
        raise ValueError(
            "Mismatched configuration, model, or adapter. Use a fresh output directory."
        )
    if not path.exists():
        path.write_text(json.dumps(signature, indent=2) + "\n")
    fingerprint(args.model, args.out)
    random.seed(cfg["train_seed"])
    mx.random.seed(cfg["train_seed"])
    rollout.TOKEN_LIMIT = cfg["output"]
    return cfg


def load(args):
    for port in [18269]:
        with socket.socket() as sock:
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                raise RuntimeError(
                    "Web Zap is already running. Run the native study when it is idle."
                )
    mx.set_cache_limit(1024**3)
    if args.model.resolve() == DEFAULT.resolve():
        from zap.service import local_loader

        return local_loader(RUNTIME, None, memory_head=args.prior)
    engine = Native(args.model)
    install(engine.model, engine.tokenizer, args.prior)
    return engine


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "stage",
        choices=[
            "installed",
            "trained",
            "capture",
            "fit",
            "probe",
            "locator",
            "reader",
            "report",
        ],
    )
    p.add_argument("--model", type=Path, default=DEFAULT)
    p.add_argument("--prior", type=Path, default=rollout.WEB)
    p.add_argument("--config", type=Path, default=HERE / "settings.json")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    cfg = configure(a)
    if a.stage in ("installed", "trained"):
        e = load(a)
        if a.stage == "trained":
            from .adapter import attach

            attach(e, a.out / "adapter.npz", cfg["strength"])
        from zap.ledger import Conflict

        try:
            rollout.trajectory(
                e,
                a.out,
                a.stage,
                cfg["calendar_seed"],
                cfg["days"],
                cfg["scale"],
                stop_if=stalled,
            )
        except Conflict as exc:
            if "context limit exceeded" not in str(exc):
                raise
            calendar = a.out / (a.stage + ".jsonl")
            count = len(calendar.read_text().splitlines())
            if not count:
                raise
            (a.out / (a.stage + "-capacity.json")).write_text(
                json.dumps(dict(days=count, limit=180224, reason=str(exc)), indent=2)
                + "\n"
            )
            print("Physical context limit after", count, "recorded days.")
    elif a.stage == "report":
        from .report import build

        build(a.out)
    elif a.stage == "reader":
        from .reader import run

        run(load(a), a.out, cfg)
    elif a.stage == "locator":
        from .probe import locators

        locators(load(a), a.out, cfg)
    elif a.stage == "probe":
        from .probe import run

        run(load(a), a.out, cfg)
    else:
        from . import adapter

        if a.stage == "capture":
            adapter.capture(load(a), a.out, cfg)
        else:
            adapter.fit(a.out, cfg)


if __name__ == "__main__":
    main()

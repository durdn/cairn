"""Portable CLI. Only the live run needs the native Mac engine."""

from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DEFAULT = ROOT / "zap/study/results/recovery"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def refit(src, out, overrides=None):
    import numpy as np
    from .adapter import fit

    original = json.loads((src / "run.json").read_text())
    cfg = original["config"]
    if overrides:
        if any(value <= 0 for value in overrides.values()):
            raise ValueError("Choose positive parameters.")
        cfg.update(overrides)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("Give refit an empty directory")
    shutil.copyfile(src / "features.npz", out / "features.npz")
    fit(out, cfg)
    (out / "run.json").write_text(json.dumps(original, indent=2) + "\n")
    comparison = {}
    if (src / "reader-features.npz").is_file() and not overrides:
        from .reader import fit as fit_reader

        shutil.copyfile(src / "reader-features.npz", out / "reader-features.npz")
        fit_reader(out)
        with np.load(src / "reader.npz") as old, np.load(out / "reader.npz") as new:
            assert set(old.files) == set(new.files)
            for key in old:
                comparison["reader." + key] = float(np.max(np.abs(old[key] - new[key])))
                np.testing.assert_allclose(old[key], new[key], atol=3e-4, rtol=3e-4)
    if overrides:
        print("Trained offline. Evaluation requires an independent native run.")
        return
    with np.load(src / "adapter.npz") as saved, np.load(out / "adapter.npz") as new:
        assert set(saved.files) == set(new.files)
        comparison.update(
            {key: float(np.max(np.abs(saved[key] - new[key]))) for key in saved}
        )
        for k in saved:
            np.testing.assert_allclose(new[k], saved[k], atol=3e-4, rtol=3e-4)
    (out / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
    print("Maximum absolute differences", comparison)


def run(a):
    runtime = Path(
        os.environ.get(
            "INKLING_RUNTIME",
            Path.home() / "Library/Application Support/Zap",
        )
    ).resolve()
    python = Path(
        os.environ.get("INKLING_PYTHON", runtime / "current/bin/python")
    ).absolute()
    if not python.is_file():
        raise SystemExit("Set INKLING_PYTHON to the pinned native interpreter.")
    cfg = json.loads(a.config.read_text())
    for key in ("calendar_seed", "train_seed", "test_seed", "days", "rank", "strength"):
        if getattr(a, key) is not None:
            cfg[key] = getattr(a, key)
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    model = (a.model or runtime / "models/Inkling-2-Mini").resolve()
    prior = a.prior.resolve()
    from .bundle import FILES

    files = [
        *(ROOT / f for f in FILES if f.endswith(".py")),
        *sorted(HERE.glob("*.py")),
        HERE / "demonstrations.json",
        HERE / "retry_cases.json",
        HERE / "stale-job.json",
    ]
    plan = dict(
        config=cfg,
        prior=digest(prior),
        sources={str(p.relative_to(ROOT)): digest(p) for p in files},
    )
    f = out / "plan.json"
    if any(out.iterdir()):
        if not a.resume or not f.exists() or json.loads(f.read_text()) != plan:
            raise SystemExit(
                "Use an empty output directory or --resume with the same recipe."
            )
    f.write_text(json.dumps(plan, indent=2) + "\n")
    config = out / "settings.json"
    config.write_text(json.dumps(cfg, indent=2) + "\n")
    env = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHONDONTWRITEBYTECODE="1",
        VECLIB_MAXIMUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT), str(runtime / "candidates/v0.8.6rc1/site")]
    )
    for step in (
        "installed",
        "capture",
        "fit",
        "probe",
        "trained",
        "locator",
        "reader",
    ):
        stamp = out / (step + ".ok")
        if stamp.exists():
            for name, sha in json.loads(stamp.read_text()).items():
                if digest(out / name) != sha:
                    raise ValueError("Changed stage data " + name)
            continue
        print("Starting", step, flush=True)
        subprocess.run(
            [
                str(python),
                "-P",
                "-u",
                "-m",
                "zap.study.recovery.runner",
                step,
                "--out",
                str(out),
                "--config",
                str(config),
                "--model",
                str(model),
                "--prior",
                str(prior),
            ],
            check=True,
            cwd=ROOT,
            env=env,
        )
        names = {
            "reader": [
                "reader-features.npz",
                "reader-fit.json",
                "reader.npz",
                "regression.json",
                "reader.jsonl",
                "installed-audit.jsonl",
                "trained-audit.jsonl",
                "reader-audit.jsonl",
            ],
            "locator": ["installed-locator.jsonl", "trained-locator.jsonl"],
            "capture": ["features.npz"],
            "fit": ["adapter.npz", "fit.json"],
            "probe": [
                s + "-" + k + ".jsonl"
                for s in ["installed", "trained"]
                for k in ["probe", "retries"]
            ],
        }.get(step, [step + ".jsonl"])
        names += ["run.json", "engine.json"]
        if (
            step in ("installed", "trained")
            and (out / (step + "-capacity.json")).exists()
        ):
            names.append(step + "-capacity.json")
        pending = stamp.with_suffix(".pending")
        pending.write_text(
            json.dumps({name: digest(out / name) for name in names}, indent=2) + "\n"
        )
        pending.replace(stamp)
    from .report import build

    build(out)


def main():
    parser = argparse.ArgumentParser(
        prog="python3 -m zap.study.recovery", description=__doc__
    )
    cmd = parser.add_subparsers(dest="command", required=True)
    live = cmd.add_parser(
        "run", help="Generate new native trials and train in isolation"
    )
    live.add_argument("--model", type=Path)
    live.add_argument(
        "--prior", type=Path, default=DEFAULT.parent / "autonomy/memory-head.npz"
    )
    live.add_argument("--out", type=Path, required=True)
    live.add_argument("--config", type=Path, default=HERE / "settings.json")
    live.add_argument("--resume", action="store_true")
    for k in ("calendar-seed", "train-seed", "test-seed", "days", "rank", "strength"):
        live.add_argument("--" + k, type=float if k == "strength" else int)
    train = cmd.add_parser(
        "train",
        help="Fit a variant on the same frozen features, without native inference",
    )
    train.add_argument("--from-run", type=Path, default=DEFAULT)
    train.add_argument("--out", type=Path, required=True)
    train.add_argument("--rank", type=int, required=True)
    train.add_argument("--epochs", type=int)
    for name, description in {
        "report": "Replay the results and rebuild the interactive report",
        "check": "Check saved actions and scores against fresh tool fixtures",
        "refit": "Reproduce the included weights with NumPy and compare every array",
        "bundle": "Export a verified run, training code and checksums as a local ZIP",
    }.items():
        p = cmd.add_parser(name, help=description)
        p.add_argument("--from-run", type=Path, default=DEFAULT)
        if name in ("refit", "bundle"):
            p.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    if not __debug__:
        raise SystemExit("Verification requires assertions. Remove -O.")
    if a.command == "run":
        run(a)
    elif a.command == "train":
        changes = {"rank": a.rank}
        if a.epochs is not None:
            changes["epochs"] = a.epochs
        refit(a.from_run, a.out, changes)
    elif a.command == "refit":
        refit(a.from_run, a.out)
    elif a.command == "bundle":
        from .bundle import bundle

        bundle(a.from_run, a.out)
    elif a.command == "check":
        from .verify import validate

        print(validate(a.from_run))
    else:
        from .report import build

        build(a.from_run)


if __name__ == "__main__":
    main()

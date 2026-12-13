"""Build a local, explicitly allowlisted source and result archive."""

from pathlib import Path
import json
import zipfile

BASE = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
FILES = [
    *(
        "zap/" + f + ".py"
        for f in (
            "__init__",
            "chat",
            "checkpoint",
            "ledger",
            "memory_head",
            "native",
            "native_checkpoint",
            "service",
            "session",
            "session_history",
            "surgery",
            "targets",
            "working_memory",
        )
    ),
    "zap/study/__init__.py",
    "zap/study/core.py",
    *(
        "zap/study/field/" + f + ".py"
        for f in ["__init__", "office", "rollout", "report", "verify"]
    ),
    "zap/study/results/autonomy/memory-head.npz",
    "zap/tests/test_recovery.py",
]
DATA = [
    "settings.json",
    "small.json",
    "demonstrations.json",
    "retry_cases.json",
    "stale-job.json",
    "README.md",
    "requirements-refit.txt",
]
ARTIFACTS = [
    "run.json",
    "engine.json",
    "reader.npz",
    "regression.json",
    "reader-fit.json",
    "reader-features.npz",
    "reader.jsonl",
    "installed-audit.jsonl",
    "trained-audit.jsonl",
    "reader-audit.jsonl",
    "features.npz",
    "adapter.npz",
    "fit.json",
    "results.json",
    "report.html",
    *(
        arm + k + ".jsonl"
        for arm in ("installed", "trained")
        for k in ("", "-probe", "-retries", "-locator")
    ),
]


def bundle(root, path):
    from .verify import validate

    validate(root)
    from .__main__ import digest

    if (
        digest(BASE / "zap/study/results/autonomy/memory-head.npz")
        != json.loads((root / "run.json").read_text())["prior"]
    ):
        raise ValueError("This bundle expects the shipped starting adapter")
    files = {name: BASE / name for name in FILES}
    for name in [
        *DATA,
        *(
            k + ".py"
            for k in (
                "__init__",
                "__main__",
                "adapter",
                "bundle",
                "lessons",
                "probe",
                "reader",
                "regression",
                "report",
                "runner",
                "verify",
            )
        ),
    ]:
        files["zap/study/recovery/" + name] = HERE / name
    for k in ARTIFACTS:
        files["zap/study/results/recovery/" + k] = root / k
    for arm in ("installed", "trained"):
        limit = arm + "-capacity.json"
        if (root / limit).is_file():
            files["zap/study/results/recovery/" + limit] = root / limit
    if (root / "interpretation.json").exists():
        files["zap/study/results/recovery/interpretation.json"] = (
            root / "interpretation.json"
        )
    intro = (
        (HERE / "README.md")
        .read_text()
        .replace(
            "](../results/recovery/report.html)",
            "](zap/study/results/recovery/report.html)",
        )
        .encode()
    )
    hashes = {name: digest(p) for name, p in sorted(files.items())}
    from hashlib import sha256

    hashes["README.md"] = sha256(intro).hexdigest()
    checksum = "".join(f"{v}  {k}\n" for k, v in hashes.items()).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for name, p in sorted(files.items()):
            info = zipfile.ZipInfo("inkling-recovery/" + name)
            info.external_attr = 0o644 << 16
            z.writestr(info, p.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
        z.writestr(zipfile.ZipInfo("inkling-recovery/README.md"), intro)
        z.writestr(zipfile.ZipInfo("inkling-recovery/SHA256SUMS"), checksum)
    print(path, path.stat().st_size, digest(path))

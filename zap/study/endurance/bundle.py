"""Write only the study sources, synthetic trials, selected weights and checksums."""

from pathlib import Path
from hashlib import sha256
import argparse
import json
import zipfile
from zap.study.recovery.bundle import BASE, FILES, DATA
from .verify import OUT, verify, verify_paper, verify_cold
from .report import build, load

HERE = Path(__file__).resolve().parent


def audit():
    j = load("journal")
    selected = load("selected")
    chosen = selected["checkpoint"]
    assert chosen in j["weights"] and chosen == Path(chosen).name
    assert (
        sha256((OUT / chosen).read_bytes()).hexdigest()
        == selected["checkpoint_sha256"]
        == load("distance")["weights"]
    )
    assert (
        sha256((OUT / "distance.jsonl").read_bytes()).hexdigest()
        == selected["study_log_sha256"]
    )
    assert selected["checkpoint_sha256"] == load("located")["weights"]
    assert (
        load("mixed")["base"]
        == sha256((OUT / "tuned.e10.npz").read_bytes()).hexdigest()
    )
    assert (
        load("tuned")["base"]
        == sha256((OUT / "retain.e18.npz").read_bytes()).hexdigest()
    )
    if any(r[0] == "continuous" for r in j["runs"]):
        from .verify import read

        control = read(OUT / "continuous.jsonl")
        original = read(OUT / "distance.jsonl")
        assert len(control) == 32 and all(not r["restored"] for r in control)
        assert all(
            r[k] == s[k]
            for r, s in zip(control, original)
            for k in ["live", "freed", "primary", "audit", "prompt"]
        )
    listed = set(j["weights"])
    known = {sha256((OUT / name).read_bytes()).hexdigest() for name in listed}
    for name, *_ in j["runs"] + j["news"] + j.get("configs", []):
        assert load(name)["weights"] in known | {"installed"}, name
    for name, *_ in j["runs"]:
        print(
            name,
            verify(OUT / (name + ".jsonl"), allow_partial=name in j.get("partial", [])),
            flush=True,
        )
    for name, *_ in j["news"]:
        print(name, verify_paper(name))
    for name, *_ in j.get("configs", []):
        from .configs import verify_configs

        print(name, verify_configs(OUT / name))
    for name in j["cold"]:
        print(name, verify_cold(name))
    build()
    return j


def files(j):
    paths = {BASE / f for f in FILES}
    paths.update(
        [
            BASE / "zap/tests/test_endurance.py",
            HERE.parent / "news_stories.py",
            HERE.parent / "performance.sh",
        ]
    )
    recovery = HERE.parent / "recovery"
    paths.update(recovery / f for f in DATA)
    paths.update(recovery.glob("*.py"))
    paths.update(
        OUT.parent / "recovery" / f
        for f in ["adapter.npz", "run.json", "engine.json", "features.npz"]
    )
    paths.update(
        HERE / f
        for f in [
            "README.md",
            "old_notes.json",
            "style.css",
            "refit.sh",
            "train_release.sh",
            "pin.sh",
            "marathon.sh",
            "long.sh",
            "transfer.sh",
        ]
    )
    paths.update(HERE.glob("*.py"))
    results = {
        "journal.json",
        "report.html",
        "ceiling.json",
        "boundaries.json",
        "engine.json",
        "pairs.npz",
        "wide.jsonl",
        "wide.npz",
        *j["weights"],
        *j.get("additional", []),
    }
    for name in ("mix", "loop23", "final", "paired", "anchor", "cosine", "retain"):
        if (OUT / (name + ".json")).exists():
            results.add(name + ".json")
    for name, *_ in j["runs"] + j["news"] + j.get("configs", []):
        results.update(name + suffix for suffix in (".json", ".jsonl", ".scores.json"))
    for name, *_ in j.get("pressure", []):
        results.add(name + ".pressure.json")
    for name in j.get("forks", []):
        results.add(name + ".json")
    for name, *_ in j["patches"]:
        results.add(name + ".patch.json")
        if (OUT / (name + ".saliency.json")).is_file():
            results.add(name + ".saliency.json")
    for name in j["cold"]:
        results.add(name + ".cold.jsonl")
    for name in results:
        if name != Path(name).name or Path(name).suffix not in {
            ".npz",
            ".html",
            ".json",
            ".jsonl",
        }:
            raise ValueError(name)
        paths.add(OUT / name)
    return sorted(paths)


def bundle(path, cache=False):
    hashes = {}

    def add(name, data):
        hashes[name] = sha256(data).hexdigest()
        entry = zipfile.ZipInfo("inkling-endurance/" + name)
        entry.external_attr = 0o644 << 16
        archive.writestr(
            entry, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=1
        )

    if cache:
        manifest = load("reference.inputs")
        parts = []
        for f, digest in manifest["files"].items():
            p = OUT / f
            if (
                not p.resolve().is_relative_to(OUT.resolve())
                or p.suffix not in {".npy", ".npz"}
                or sha256(p.read_bytes()).hexdigest() != digest
            ):
                raise ValueError(f)
            parts.append(p)
    else:
        parts = files(audit())
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "x") as archive:
        for p in parts:
            payload = p.read_bytes()
            if p.suffix in (".json", ".jsonl", ".html") and b"/Users/" in payload:
                raise ValueError("Local path in " + p.name)
            add(str(p.relative_to(BASE)), payload)
        if not cache:
            add(
                "README.md",
                (HERE / "README.md")
                .read_text()
                .replace(
                    "](../results/endurance/report.html)",
                    "](zap/study/results/endurance/report.html)",
                )
                .encode(),
            )
        checksum = "".join(f"{v}  {k}\n" for k, v in sorted(hashes.items()))
        add("CACHE-SHA256SUMS" if cache else "SHA256SUMS", checksum.encode())
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(1024**2), b""):
            h.update(buf)
    print(
        json.dumps(
            dict(
                path=str(path),
                bytes=path.stat().st_size,
                sha256=h.hexdigest(),
                count=len(hashes),
            )
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path, nargs="?")
    p.add_argument("--cache", action="store_true")
    a = p.parse_args()
    if a.path:
        bundle(a.path, a.cache)
    else:
        audit()

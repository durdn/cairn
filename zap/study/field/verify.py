"""Independently replay tool requests against fresh files, Git, and SQLite."""

import argparse
from pathlib import Path

from .office import OUT, Office
from .report import read
import json


def verify_job(world, p):
    for e in p["events"]:
        assert world.invoke(e["name"], e["args"]) == e["result"], (world.job, e["name"])
    score = world.score(p["answer"])
    score["exact"] &= p["complete"] and p["trace"][-1]["finish"] != "length"
    for k, v in score.items():
        assert p[k] == (list(v) if isinstance(v, tuple) else v), (world.job, k)
    if "later" in p:
        world.scale = 2
        assert world.start() == p["later"]["prompt"]
        verify_job(world, p["later"])


def verify_probe(world, probe):
    item = world.jobs[probe["source"]]
    region = next(x for x in item["codes"] if x != item["region"])
    assert probe["expected"] == item["codes"][region] and region in probe["prompt"]
    for attempt in [probe] + ([probe["retry"]] if "retry" in probe else []):
        before = len(world.rows())
        for e in attempt["events"]:
            assert world.invoke(e["name"], e["args"]) == e["result"]
        assert len(world.rows()) == before
        assert not any(e["name"] == "submit" for e in attempt["events"])
        if attempt["correct"]:
            assert attempt["trace"][-1]["finish"] != "length"
            assert probe["expected"] in attempt["answer"]
        assert attempt["right_file"] == any(
            e["name"] == "read"
            and str(e["args"].get("path")).removeprefix("git:")
            == item["source"].removeprefix("git:")
            for e in attempt["events"]
        )


def verify(path):
    data = read(path)
    office = Office(data[0]["seed"], len(data), data[0]["scale"])
    pairs = 0
    try:
        for row in data:
            prompt = office.start()
            assert row["prompt"] == prompt
            if row["pair"]:
                pairs += 1
                opened = set(office.opened)
                # A two-day pair is the only pair in its sequence.
                if "later" in row["primary"]:
                    extra = Office(row["seed"], 2, row["scale"])
                    try:
                        assert extra.start() == prompt
                        verify_job(extra, row["pair"]["alternative"])
                    finally:
                        extra.close()
                else:
                    verify_job(office, row["pair"]["alternative"])
                    office.db.execute("DELETE FROM posted WHERE job=?", (office.job,))
                    office.opened = opened
                    office.log = []
            verify_job(office, row["primary"])
            if row.get("audit"):
                verify_probe(office, row["audit"])
    finally:
        office.close()
    return dict(rows=len(data), pairs=pairs)


def run(root):
    result = {
        p.name: verify(p)
        for p in sorted(root.glob("*.jsonl"))
        if not p.name.startswith("web-")
    }
    (root / "verified.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    run(parser.parse_args().out)

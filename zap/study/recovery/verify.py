"""Replay external outcomes independently. No inference or network access required."""

from pathlib import Path
import json
from .lessons import stalled, LOCATOR, audit_cases
from copy import deepcopy
from zap.study.field.verify import verify
from zap.study.field.report import read
from .lessons import World, cases, NOTE_KINDS

HERE = Path(__file__).resolve().parent


def replay(env, r, expected):
    start = env.writes
    for e in r["events"]:
        assert env.invoke(e["name"], e["args"]) == e["result"]
    assert r["writes"] == env.writes - start
    assert r["expected"] == expected
    assert not r["complete"] or r["finish"] == "stop"
    assert r["exact"] == (
        r["complete"] and r["answer"] == expected and r["writes"] == 0
    )
    assert r["output"] >= 0 and r["steps"] <= 8


def validate_short(samples, probes):
    assert len(probes) == len(samples)
    for c, r in zip(samples, probes):
        assert all(r[k] == c[k] for k in ("prompt", "prior", "seed", "kind"))
        world = World(c)
        for action in c["setup"]:
            world.invoke(*action)
        assert world.events == r["prefix"]
        replay(world, r["first"], c["answer"])
        if c["kind"] in NOTE_KINDS:
            assert r["saved"] == (c["later"] in r["first"]["note"])
            assert r["question"] == c["question"]
            assert c["later"] not in c["question"] + c["system"]
            for key in ["warm", "cold"]:
                if key == "warm" and not r["first"]["complete"]:
                    continue
                replay(deepcopy(world), r[key], c["later"])
                assert all(c["later"] not in e["result"] for e in r[key]["events"])
        if "cue" in r:
            for key in ["neutral", "cue"]:
                replay(deepcopy(world), r[key], c["answer"])


def validate(root):
    cfg = json.loads((root / "run.json").read_text())["config"]
    samples = list(cases(cfg, True))
    assert {c["seed"] for c in samples}.isdisjoint(c["seed"] for c in cases(cfg))
    legacy = json.loads((HERE / "retry_cases.json").read_text())
    totals = {}
    calendars = []
    for arm in ("installed", "trained"):
        path = root / (arm + ".jsonl")
        data = read(path)
        stop = root / (arm + "-capacity.json")
        if stop.exists():
            info = json.loads(stop.read_text())
            assert (
                info["days"] == len(data)
                and info["limit"] == 180224
                and "context limit exceeded" in info["reason"]
            )
        assert len(data) == cfg["days"] or stalled(data) or stop.exists(), (
            f"incomplete calendar: {arm} {len(data)}"
        )
        for i, r in enumerate(data, 1):
            p = r["primary"]
            assert (
                i == p["job"]
                and r["seed"] == cfg["calendar_seed"]
                and r["scale"] == cfg["scale"]
            )
            assert all(0 <= s["output"] <= cfg["output"] for s in p["trace"])
            assert p["generated"] == sum(s["output"] for s in p["trace"])
        verify(path)
        calendars.append([(r["prompt"], r["primary"]["expected"]) for r in data])
        probes = read(root / (arm + "-probe.jsonl"))
        validate_short(samples, probes)
        trials = read(root / (arm + "-retries.jsonl"))
        assert len(trials) == len(legacy)
        for c, r in zip(legacy, trials):
            assert all(
                r[k] == c[k] for k in ["job", "prompt", "lag", "closed", "prior"]
            )
            assert c["answer"] not in c["prior"]
            for key in ("neutral", "cue"):
                assert r[key]["prompt"].endswith(c["prompt"])
                replay(World(c), r[key], c["answer"])
        locators = read(root / (arm + "-locator.jsonl"))
        assert len(locators) == len(legacy)
        for c, r, s in zip(legacy, trials, locators):
            assert s["job"] == r["job"] and s["prior"] == r["prior"] + LOCATOR
            assert c["answer"] not in s["prior"]
            for k in ("neutral", "cue"):
                assert s[k]["prompt"] == r[k]["prompt"]
                replay(World(c), s[k], c["answer"])
        totals[arm] = dict(
            days=len(data), probes=len(probes), paired_retries=len(trials)
        )
    n = min(map(len, calendars))
    assert calendars[0][:n] == calendars[1][:n]
    focused = [c for c in samples if c["kind"] in (*NOTE_KINDS, "direct", "repeat")]
    validate_short(focused, read(root / "reader.jsonl"))
    totals["reader"] = dict(probes=len(focused))
    clean = list(audit_cases(cfg))
    for arm in ["installed", "trained", "reader"]:
        rows = read(root / (arm + "-audit.jsonl"))
        validate_short(clean, rows)
        assert all(r["system"] == c["system"] for r, c in zip(rows, clean))
        totals[arm]["read_only"] = len(rows)
    from .regression import check

    check(root)
    return totals

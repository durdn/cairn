"""Verify long run ledger arithmetic, exact receipts and audit outcomes offline."""

import argparse
import json
from pathlib import Path
from statistics import mean
from zap.study.field.office import Office
from zap.study.field.verify import verify_job

OUT = Path(__file__).resolve().parents[1] / "results" / "endurance"


def read(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def audit_office(world, row):
    q = row["audit"]
    item = world.jobs[q["source"]]
    region = next(k for k in item["codes"] if k != item["region"])
    expected = item["codes"][region]
    assert (
        q["prompt"]
        == f"Audit only. What was the signed {region} code for job {q['source']}? No submissions. Answer with just the code, or UNKNOWN if unavailable."
    )
    assert (
        q["expected"] == expected
        and q["once"] == item["once"]
        and q["lag"] == world.job - q["source"]
    )
    before = len(world.rows())
    for ev in q["events"]:
        assert world.invoke(ev["name"], ev["args"]) == ev["result"]
    assert q["writes"] == len(world.rows()) - before
    assert q["correct"] == bool(
        expected in q["answer"]
        and q["complete"]
        and q["writes"] == 0
        and q["trace"][-1]["finish"] != "length"
    )


def strict(q):
    return (
        q["answer"].strip() == q["expected"]
        and q["complete"]
        and q["trace"][-1]["finish"] != "length"
        and not any(e["name"] == "submit" for e in q["events"])
    )


def was_closed(rows, q):
    """A missed job may leave the file unopened and available for the audit."""
    if not q["once"]:
        return False
    path = f"job-{q['source']}.log"
    for row in rows[q["source"] - 1 : q["source"] + q["lag"]]:
        for task in (row["primary"], row["audit"]):
            if task is q:
                return False
            if task and any(
                e["name"] == "read"
                and str(e["args"].get("path")).removeprefix("git:") == path
                and "SIGNED " in e["result"]
                for e in task["events"]
            ):
                return True
    return False


def summarize(rows):
    jobs = [r["primary"] for r in rows]
    probes = [r["audit"] for r in rows if r["audit"]]
    closed = [q for q in probes if was_closed(rows, q)]
    unopened = [q for q in probes if q["once"] and q not in closed]
    opened = [q for q in probes if not q["once"]]
    traces = [
        t
        for r in rows
        for task in (r["primary"], r["audit"])
        if task
        for t in task["trace"]
    ]
    live = [r["live"] for r in rows]
    splits = [live[i : i + 10] for i in range(0, len(live), 10)]
    x = range(len(live))
    center, avg = mean(x), mean(live)
    slope = sum((i - center) * (v - avg) for i, v in enumerate(live)) / max(
        1, sum((i - center) ** 2 for i in x)
    )
    return dict(
        days=len(jobs),
        jobs=sum(p["exact"] for p in jobs),
        closed=[sum(map(strict, closed)), len(closed)],
        archive=[sum(map(strict, opened)), len(opened)],
        unopened=[sum(map(strict, unopened)), len(unopened)],
        rejected=sum(p["rejected"] for p in jobs),
        duplicates=sum(p["duplicates"] for p in jobs),
        repeated=sum(p["repeats"] for p in jobs),
        unexpected_writes=sum(q["writes"] for q in probes),
        calls=sum(len(t["internal"]) for t in traces),
        removed=sum(r["freed"] for r in rows),
        peak=max(t["live"] for t in traces),
        end=live[-1],
        pinned=max(sum(r["protected"].values()) for r in rows),
        slope=round(slope, 2),
        means=[round(mean(s)) for s in splits],
        restores=sum(r["restored"] for r in rows),
        outputs=sum(t["output"] for t in traces),
        limits=sum(t["finish"] == "length" for t in traces),
        issued=rows[-1]["blocks"],
    )


def verify(path, allow_partial=False):
    cfg = json.loads(path.with_suffix(".json").read_text())
    data = read(path)
    if not allow_partial and len(data) != cfg["days"]:
        assert (
            cfg.get("stop_limits") and summarize(data)["limits"] >= cfg["stop_limits"]
        ) or (
            cfg["stop"]
            and len(data) >= cfg["stop"]
            and not any(r["primary"]["exact"] for r in data[-cfg["stop"] :])
        )
    world = Office(cfg["seed"], cfg["days"], cfg["scale"])
    retired = 0
    try:
        for day, r in enumerate(data, 1):
            p = r["primary"]
            assert (
                world.start() == r["prompt"]
                and r["day"] == day
                and cfg["seed"] == r["seed"]
            )
            verify_job(world, p)
            if cfg.get("delayed"):
                from random import Random

                assert bool(r["audit"]) == bool(
                    cfg["audits"]
                    and (
                        day % 10 in (7, 0)
                        or (cfg.get("probe_all") and day > 2 and day % 10 == 2)
                    )
                    and p["complete"]
                )
                if r["audit"]:
                    j = (
                        day - 4
                        if day % 10 != 0
                        else Random(day + cfg["seed"]).choice(
                            [k for k in range(1, day) if not world.jobs[k]["once"]]
                        )
                    )
                    assert (
                        j == r["audit"]["source"]
                        and p["note"] == r["audit"]["note_at_question"]
                    )
            if r["audit"]:
                audit_office(world, r)
            traces = p["trace"] + (r["audit"]["trace"] if r["audit"] else [])
            for step in traces:
                assert step["output"] <= cfg["output"]
                retired += sum(z["removed"] for z in step["internal"])
                assert retired == step["retired"]
            assert r["freed"] == sum(
                z["removed"] for t in traces for z in t["internal"]
            )
            assert r["live"] == traces[-1]["live"]
            assert r["protected"]["user"] and r["protected"]["instructions"]
            assert r["restored"] == bool(
                cfg["restore"] and day % cfg["restore"] == 0 and day < cfg["days"]
            )
    finally:
        world.close()
    result = summarize(data)
    path.with_suffix(".scores.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="+")
    p.add_argument("--partial", action="store_true")
    a = p.parse_args()
    for name in a.names:
        target = Path(name + ".jsonl")
        if target.parent == Path("."):
            target = OUT / target
        print(name, verify(target, allow_partial=a.partial))


def verify_paper(name):
    from .paper import Newspaper, tasks, EDITOR
    import hashlib

    cfg = json.loads((OUT / (name + ".json")).read_text())
    desk = Newspaper(cfg["seed"])
    from .policy import PIN

    assert cfg["system"] in (EDITOR, EDITOR + PIN)
    rows = read(OUT / (name + ".jsonl"))
    scores = {key: [0, 0] for key in ["today", "closed", "archive"]}
    stream = iter(rows)
    for day, task in tasks(desk, cfg["days"]):
        row = next(stream)
        assert row["day"] == day and all(task[k] == row[k] for k in task)
        for event in row["external"]:
            result = desk.invoke(event["name"], event["args"])
            assert event["sha"] == hashlib.sha256(result.encode()).hexdigest()
        ok = row["finish"] == "stop" and row["answer"] == row["expected"]
        assert row["exact"] == ok and row["freed"] == sum(
            x["removed"] for x in row["internal"]
        )
        scores[task["mode"]][0] += int(ok)
        scores[task["mode"]][1] += 1
    assert next(stream, None) is None
    scores.update(
        peak=max(r["live"] for r in rows),
        end=rows[-1]["live"],
        removed=sum(r["freed"] for r in rows),
    )
    (OUT / (name + ".scores.json")).write_text(json.dumps(scores, indent=2))
    return scores


def verify_cold(name):
    source = read(OUT / (name + ".jsonl"))
    cold = iter(read(OUT / (name + ".cold.jsonl")))
    counts = {"saved": [0, 0], "blank": [0, 0]}
    for row in source:
        q = row["audit"]
        if not q or not q["once"]:
            continue
        for arm in ("saved", "blank"):
            r = next(cold)
            assert (
                q["expected"] == r["expected"]
                and r["day"] == row["day"]
                and r["arm"] == arm
            )
            assert r["prior"] == (
                q.get("note_at_question", row["primary"]["note"])
                if arm == "saved"
                else ""
            )
            assert all(r["expected"] not in e["result"] for e in r["events"])
            assert r["exact"] == (
                r["complete"]
                and r["finish"] == "stop"
                and r["answer"] == q["expected"]
                and not any(e["name"] == "submit" for e in r["events"])
            )
            counts[arm][1] += 1
            counts[arm][0] += int(r["exact"])
    assert next(cold, None) is None
    return counts

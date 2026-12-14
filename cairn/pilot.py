"""Short diagnostic runs on previously observed failures and an editing success."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import pairs
from pairs_verify import read, require, sha, verify_attempt, verify_gate
from stalls import CycleGuard, WARNING, fingerprint, verified


# Select before generating anything. No training or inference on saved transcripts.
TRIALS = [
    ("character-creation-e8ab850a", "guard", "confirm"),
    ("zb-qual-41f4822", "confirm", "silent"),
    ("ood-s-go-ndjson", "silent", "confirm"),
]


def effects(entries):
    """Replay the warning rule on the Pi record, without returning any tool data."""
    guard = CycleGuard()
    recent, episodes = [], []
    seen, results = set(), {}
    writes = duplicates = turn = 0
    for row in entries:
        m = row.get("message", {})
        if m.get("role") == "toolResult":
            key = m["toolCallId"]
            require(key not in results, "duplicate result")
            results[key] = (m, datetime.fromisoformat(row["timestamp"]))
    waiting = None
    for row in entries:
        m = row.get("message", {})
        if m.get("role") == "user":
            guard = CycleGuard()
            recent.clear()
            waiting = None
        if m.get("role") != "assistant" or m.get("stopReason") in ("error", "aborted"):
            continue
        turn += 1
        calls = [b for b in m["content"] if b["type"] == "toolCall"]
        width = None
        for b in calls:
            name, args = b["name"], b["arguments"]
            key = fingerprint([name, args])
            if waiting and key not in waiting[0]:
                elapsed = (datetime.fromisoformat(row["timestamp"]) - waiting[1]).total_seconds()
                episodes[-1].update(distinct_turn=turn, distinct_s=round(elapsed, 3))
                waiting = None
            if b["id"] not in results:
                guard = CycleGuard()
                recent.clear()
                width = None
                continue
            result, _ = results[b["id"]]
            if name in ("write", "edit", "apply_patch") and not result["isError"]:
                writes += 1
                duplicates += key in seen
                seen.add(key)
            observation = [result["isError"], result["content"]]
            width = guard.observe(fingerprint([name, args, observation])) or (width if guard.active else None)
            recent = (recent + [key])[-8:]
        if width and all(b["id"] in results for b in calls):
            waiting = set(recent[-width:]), max(results[b["id"]][1] for b in calls)
            episodes.append(dict(after=turn, period=width, distinct_turn=None, distinct_s=None))
    return dict(episodes=episodes, writes=writes, duplicate_writes=duplicates)


def recovery(folder, row, pilot):
    session, = (folder / "pi/sessions").rglob("*.jsonl")
    metrics = effects(verified(session, row["session_sha256"]))
    events = verified(folder / "worker/trace.jsonl", row["trace_sha256"])
    public, actual = 0, []
    for e in events:
        if e["event"] == "warning":
            actual.append((public, e["period"]))
        if e["event"] == "turn" and not e["private"]:
            public += 1
    expected = [(e["after"], e["period"]) for e in metrics["episodes"]] if pilot == "guard" else []
    # A timeout can land between the last result and its next worker request.
    require(actual == expected or (row["timeout"] and expected and expected[-1][0] == public
                                   and actual == expected[:-1]), "warning differs from Pi observations")
    return dict(metrics, warnings=len(actual))


def replay(root):
    """Passive baseline. Report opportunities, never counterfactual recoveries."""
    data = {}
    for seal in sorted((root / "pairs").glob("*/verified.json")):
        pair = read(seal)
        for arm in "AB":
            row = pair[arm]
            metrics = recovery(seal.parent / arm, row, None)
            if metrics["episodes"] or metrics["duplicate_writes"]:
                data[seal.parent.name + "/" + arm] = dict(metrics, passed=row["passed"])
    return data


def runtime():
    pin = pairs.fingerprint()
    for name in ("pilot.py", "qualify.py"):
        pin["files"][name] = sha((pairs.HERE / name).read_bytes())
    return pin


def recipe(checks):
    pin = runtime()
    require({r["engine"] for r in read(pairs.HERE / "results.json")} == {pin["engine"]}, "unexpected engine")
    listing = pairs.output(pairs.ZB, pairs.BENCH + ["list", "--track", "agentic", "--tier", "S",
                                                   "--tier", "M", "--tier", "H", "--json"])
    tasks = pairs.schedule(json.loads(listing)["tasks"])
    controls = checks / "controls.json"
    pairs.controls_ok(read(controls), tasks)
    gate = verify_gate(checks / "gate", pin["engine"], "low", silent=True)
    by_id = {t["id"]: t["tier"] for t in tasks}
    schedule = [dict(id=task, tier=by_id[task], pilot=pilot) for task, *arms in TRIALS for pilot in arms]
    return dict(revisions=pin, settings=pairs.LOW_SETTINGS, schedule=schedule, warning=WARNING,
                controls_sha256=sha(controls.read_bytes()), gate=gate)


def freeze(root, checks):
    require(not root.exists() and not root.is_relative_to(pairs.DEV), "choose a fresh external directory")
    plan = recipe(checks)
    root.mkdir(parents=True)
    pairs.save(root / "plan.json", dict(plan, frozen=datetime.now(timezone.utc).isoformat()))
    pairs.save(root / "plan.sha256", sha((root / "plan.json").read_bytes()))


def study(root, budget=0):
    plan, rev = pairs.load_plan(root)
    require(plan["revisions"] == rev and plan["settings"] == pairs.LOW_SETTINGS
            and [(t["id"], t["pilot"]) for t in plan["schedule"]] ==
            [(tid, p) for tid, *arms in TRIALS for p in arms], "unexpected pilot plan")
    pending = {p.name for p in root.iterdir() if p.is_dir()}
    report = {}
    for task in plan["schedule"]:
        pilot = task["pilot"]
        key = task["id"] + "-" + pilot
        folder = root / key
        seal = folder / "verified.json"
        if key in pending:
            pending.remove(key)
            require(seal.is_file(), f"incomplete pilot {key}")
            row = verify_attempt(folder, task, "B", rev["engine"], "low", pilot=pilot)
            row.update(recovery(folder, row, pilot))
            require(row == read(seal), "pilot evidence changed")
        elif budget and not (root / "pause-after-attempt").exists():
            require(not pending and runtime() == rev, "check pilot schedule and runtime")
            print("Starting", key, flush=True)
            row = pairs.attempt(folder, task, "B", rev["engine"], "low", pilot=pilot)
            row.update(recovery(folder, row, pilot))
            pairs.save(seal, row)
            budget -= 1
        else:
            break
        report[key] = row
    require(not pending, "unexpected pilot evidence")
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    subs = cli.add_subparsers(dest="action", required=True)
    for action in ("replay", "freeze", "run", "report"):
        cmd = subs.add_parser(action)
        cmd.add_argument("directory", type=Path)
        if action == "freeze":
            cmd.add_argument("--checks", type=Path, required=True)
        if action == "run":
            cmd.add_argument("--gpu-released", required=True, action="store_true")
            cmd.add_argument("--attempts", type=int, choices=range(1, 2 * len(TRIALS) + 1), default=1)
    args = cli.parse_args()
    root = args.directory.resolve()
    if args.action == "freeze":
        freeze(root, args.checks)
    result = replay(root) if args.action == "replay" else study(root, getattr(args, "attempts", 0))
    print(json.dumps(result, indent=2))

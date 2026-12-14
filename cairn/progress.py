"""Read-only Zebench snapshot. Recheck sealed pairs and show an unscored tail."""
import argparse
import json
from pathlib import Path

from pairs import LOW_SETTINGS, SETTINGS, load_plan, medium
from pairs_verify import digest, read, require, verify_attempt
from stalls import tool_stalls


def records(path):
    """A writer may still be appending the last JSONL record."""
    if path.is_file():
        with path.open("rb") as stream:
            for line in stream:
                if line.endswith(b"\n"):
                    yield json.loads(line)


def activity(directory):
    events = list(records(directory / "worker/trace.jsonl"))
    turns = [e for e in events if e["event"] == "turn" and not e.get("private")]
    edits = [e for e in events if e["event"] == "edit"]
    info = dict(last_event=events[-1]["event"] if events else None, public_turns=len(turns),
                last_turn_s=turns[-1].get("seconds") if turns else None,
                last_turn_live=turns[-1]["live"] if turns else None,
                write_proposals=sum(t["write"] for t in turns), edits=len(edits),
                model_cuts=sum(e["source"] == "model" for e in edits),
                retired=sum(e["before"] - e["after"] for e in edits))
    sessions = list((directory / "pi/sessions").rglob("*.jsonl"))
    if sessions:
        session, = sessions
        stats = tool_stalls(records(session), events)
        info.update({k: stats[k] for k in ("shell_results", "repeated_shell_results",
                                          "first_cycle_turn", "longest_cycle_calls")})
    return info


def snapshot(root):
    plan, rev = load_plan(root)
    require(plan["settings"] in (SETTINGS, LOW_SETTINGS), "unknown study settings")
    effort = plan["settings"]["pi"]["defaultThinkingLevel"]
    remaining = {p.name for p in (root / "pairs").iterdir()}
    pairs, unscored = {}, {}
    next_task = None
    for task in plan["schedule"]:
        tid = task["id"]
        if task["tier"] == "H" and min(medium(pairs).values()) < 3:
            break
        if tid not in remaining:
            next_task = tid
            break
        remaining.remove(tid)
        directory = root / "pairs" / tid
        seal = directory / "verified.json"
        if not seal.is_file():
            unscored = dict(task=tid, order=task["order"], arms={
                a: activity(directory / a) for a in task["order"] if (directory / a).is_dir()})
            break
        pair = read(seal)
        require({p.name for p in directory.iterdir()} == {"A", "B", seal.name}
                and set(pair) == {"order", "tier", "A", "B"} and pair["order"] == task["order"]
                and pair["tier"] == task["tier"], "wrong pair")
        for arm in task["order"]:
            require(pair[arm] == verify_attempt(directory / arm, task, arm, rev["engine"], effort),
                    f"changed evidence for {tid}")
        pairs[tid] = pair
    require(not remaining, "unexpected attempts outside the schedule")
    scores = {}
    passes = medium(pairs)
    for arm in "AB":
        rows = [p[arm] for p in pairs.values()]
        scores[arm] = dict(passes=sum(r["passed"] for r in rows), timeouts=sum(r["timeout"] for r in rows),
                           edited=sum(r["retired"] > 0 for r in rows), medium=passes[arm])
    return dict(effort=effort, verified=len(pairs), digest=digest(pairs), scores=scores,
                unscored=unscored or None, next_if_idle=next_task,
                pause_requested=(root / "pause-after-pair").exists())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    print(json.dumps(snapshot(cli.parse_args().directory), indent=2))

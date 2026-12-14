"""Separate pressure on a soft target from an actual context limit or a better patch."""
import argparse
import json
from pathlib import Path

from pairs import study
from pairs_verify import CONTEXT, require
from stalls import verified


def extent(events):
    """Replay token counts only. Restoring deleted rows cannot predict different model decisions."""
    retired = reserve = reused = edits = maximum = 0
    expected = None
    for event in events:
        if event["event"] == "edit":
            require(expected is None, "two edits without an append")
            edits += 1
            retired += event["before"] - event["after"]
            expected = event["after"]
        elif event["event"] == "turn":
            if expected is not None:
                require(expected == event["reused"], "unexpected surviving prefix")
                reused += 1
                expected = None
            cap = 1 if event["private"] else event["cap"]
            prompt = event["reused"] + event["read"]
            maximum = max(maximum, prompt + cap)
            reserve = max(reserve, prompt + retired + cap)
    return dict(edits=edits, next_reuse=reused, retired=retired, max_reserved=maximum,
                same_turns_without_deletion=reserve)


def report(root):
    data = study(root)
    require(data["settings"]["pi"]["defaultThinkingLevel"] == "low", "expected low study")
    trials = data["attempts"]
    require(trials, "no verified pairs")
    details = {}
    for tid, pair in trials.items():
        b = pair["B"]
        events = verified(root / "pairs" / tid / "B/worker/trace.jsonl", b["trace_sha256"])
        stats = extent(events)
        require(stats["retired"] == b["retired"] and stats["max_reserved"] <= CONTEXT,
                "inconsistent token totals")
        details[tid] = dict(stats, passed=b["passed"], control_passed=pair["A"]["passed"])
    arms = {}
    for arm in "AB":
        rows = [r[arm] for r in trials.values()]
        arms[arm] = dict(passes=sum(r["passed"] for r in rows),
                         exhausted=sum(r["context_exhausted"] for r in rows),
                         peak=max(r["peak_live"] for r in rows),
                         above_target=sum(r["peak_live"] > data["settings"]["target"] for r in rows),
                         total_s=round(sum(r["seconds"] for r in rows), 3),
                         common_pass_s=round(sum(r[arm]["seconds"] for r in trials.values()
                                                 if r["A"]["passed"] and r["B"]["passed"]), 3))
    return dict(digest=data["digest"], pairs=len(trials), arms=arms,
                totals={k: sum(d[k] for d in details.values()) for k in ("edits", "retired", "next_reuse")},
                exceeds_reservation=[k for k, d in details.items() if d["same_turns_without_deletion"] > CONTEXT],
                treatment=details)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study", type=Path)
    print(json.dumps(report(cli.parse_args().study), indent=2))

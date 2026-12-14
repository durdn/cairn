"""Repetition diagnostics and an opt-in warning for isolated Zebench trials."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path


def verified_bytes(path, digest):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Changed evidence: {path.name}")
    return data


def verified(path, digest):
    return [json.loads(line) for line in verified_bytes(path, digest).splitlines()]


def fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).digest()


WARNING = ("The same tool calls returned unchanged results three times in a row. "
           "Use what you already learned. Choose a different next action, or finish if done. "
           "Do not repeat a successful write.")


class CycleGuard:
    """Keep only digests of the last 24 observations. Warn once per uninterrupted cycle."""

    def __init__(self):
        self.window = []
        self.active = None

    def observe(self, action):
        self.window.append(action)
        self.window = self.window[-24:]
        for width in range(1, len(self.window) // 3 + 1):
            if self.window[-3*width:] == self.window[-width:] * 3:
                first = self.active != width
                self.active = width
                return width if first else None
        self.active = None
        return None


def tool_stalls(entries, events):
    """Count repeated calls with identical observed results in call order.

    A cycle requires three consecutive copies, with a period of 1–8 calls.
    Never bridge a missing result. A repeated observation needn't imply a bug.
    """
    calls, results = [], {}
    turn = 0
    for row in entries:
        m = row.get("message", {})
        if m.get("role") == "assistant":
            turn += 1
            for block in m["content"]:
                if block["type"] == "toolCall":
                    calls.append((block["id"], block["name"], fingerprint(block["arguments"]), turn))
        elif m.get("role") == "toolResult":
            key = m["toolCallId"]
            if key in results:
                raise ValueError("Duplicate tool result")
            results[key] = fingerprint([m.get("isError"), m["content"]])
    actions = [(name, args, results.get(key, i)) for i, (key, name, args, _) in enumerate(calls)]
    shell = [a for a in actions if a[0] == "bash" and isinstance(a[2], bytes)]
    first, longest, period = None, 0, None
    for width in range(1, 9):
        run = 0
        for i in range(width, len(actions)):
            run = run + 1 if actions[i] == actions[i-width] else 0
            if run < 2 * width:
                continue
            begin = calls[i+1-run-width][3]
            first = begin if first is None else min(begin, first)
            if run + width > longest:
                longest, period = run + width, width
    public = 0
    pressure = cut = None
    for e in events:
        if e["event"] == "turn" and not e.get("private"):
            public += 1
        elif e["event"] == "pressure" and pressure is None:
            pressure = public + 1
        elif e["event"] == "edit" and cut is None:
            cut = public + 1
    return dict(calls=len(calls), shell_results=len(shell), repeated_shell_results=len(shell)-len(set(shell)),
                first_cycle_turn=first, longest_cycle_calls=longest, cycle_period=period,
                first_pressure_turn=pressure, first_edited_turn=cut)


def paired(root):
    rows = {}
    for seal in sorted((root / "pairs").glob("*/verified.json")):
        pair = json.loads(seal.read_bytes())
        rows[seal.parent.name] = arms = {}
        for arm in "AB":
            directory = seal.parent / arm
            session, = (directory / "pi/sessions").rglob("*.jsonl")
            arms[arm] = tool_stalls(verified(session, pair[arm]["session_sha256"]),
                                    verified(directory / "worker/trace.jsonl", pair[arm]["trace_sha256"]))
    totals = {}
    for arm in "AB":
        group = [r[arm] for r in rows.values()]
        cycles = [r for r in group if r["first_cycle_turn"]]
        totals[arm] = dict(sessions=len(group), cycles=len(cycles),
                           before_pressure=sum(not r["first_pressure_turn"] or
                                               r["first_cycle_turn"] < r["first_pressure_turn"] for r in cycles),
                           before_cut=sum(not r["first_edited_turn"] or
                                          r["first_cycle_turn"] < r["first_edited_turn"] for r in cycles),
                           **{k: sum(r[k] for r in group) for k in ("shell_results", "repeated_shell_results")})
    return dict(totals=totals, tasks=rows)


def desk(root):
    """Track committed answer spans through edits. Use only the historical trace for diagnosis."""
    end = json.loads((root / "end.json").read_bytes())
    events = verified(root / "trace.jsonl", end["trace.jsonl"])
    rows = json.loads(verified_bytes(root / "rows.json", end["rows.json"]))
    posted = {}
    for job, _, _, receipt in rows["posted"]:
        posted[job] = None if job in posted else receipt
    origins, live, revised = {}, {}, set()
    failures = {}
    starts, edits = [], []
    offered = False
    for event in events:
        job, action, t = event["job"], event["action"], event["turn"]
        if event["edit"]:
            spans = event["edit"]["spans"]
            for number, (a, b) in list(live.items()):
                if any(x <= a and b <= y for x, y in spans):
                    del live[number]
                elif any(x < b and y > a for x, y in spans):
                    raise ValueError("Partial answer cut")
                else:
                    shift = sum(y-x for x, y in spans if y <= a)
                    live[number] = (a-shift, b-shift)
            if failures:
                edits.append(dict(job=job, previous_copies=sum(n in live for n in failures)))
        onset = bool(event["offer"]) and not offered
        offered = bool(event["offer"])
        if event["phase"] != "primary":
            continue
        if event["prompt"].startswith("Routing policy revised today."):
            revised.add(job)
        answer = action.get("answer")
        if onset:
            source = origins.get(answer)
            starts.append(dict(job=job, step=event["step"], action=action.get("tool", "answer"),
                               edited=bool(event["edit"]), source=source, source_live=source in live,
                               source_revised=source in revised))
        if answer:
            if posted.get(job) == answer.strip():
                origins[answer] = job
            else:
                failures[job] = origins.get(answer)
            live[job] = (t["reused"] + t["read"], t["live"])
    return dict(starts=starts, unsupported=len(failures), last_posted=max(posted, default=None),
                by_original_job=Counter(failures.values()), later_edits=edits)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("kind", choices=("pairs", "desk"))
    cli.add_argument("directory", type=Path)
    args = cli.parse_args()
    print(json.dumps((paired if args.kind == "pairs" else desk)(args.directory), indent=2))

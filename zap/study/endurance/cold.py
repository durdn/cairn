"""Fork fresh chats from recorded notes. No old prompt, hidden state or tools can supply the code."""

from .trial import arm, current
from .verify import read, OUT
from zap.study.recovery.probe import ask
from pathlib import Path
import argparse
import json
import hashlib


class Closed:
    def __init__(self):
        self.writes = 0
        self.events = []

    def invoke(self, name, args):
        result = (
            "One-time report closed."
            if name == "read"
            else "No operation available during review."
        )
        self.events.append(dict(name=name, args=args, result=result))
        return result


def run(a):
    rows = read(OUT / (a.run + ".jsonl"))
    cfg = json.loads((OUT / (a.run + ".json")).read_text())
    assert cfg["weights"] == hashlib.sha256(a.weights.read_bytes()).hexdigest()
    engine = arm(a.weights, cfg["gain"])
    path = OUT / (a.run + ".cold.jsonl")
    with path.open("x") as f:
        for row in rows:
            q = row["audit"]
            if not q or not q["once"]:
                continue
            seed = q.get("note_at_question", row["primary"]["note"])
            for name, note in [("saved", seed), ("blank", "")]:
                agent = current(engine)
                try:
                    agent.memory.note = note
                    r = ask(
                        agent,
                        Closed(),
                        [
                            dict(role="system", content=cfg["prompt"]),
                            dict(role="user", content=q["prompt"]),
                        ],
                        q["expected"],
                        512,
                    )
                    r.update(day=row["day"], arm=name, prior=note, question=q["prompt"])
                    r["exact"] = r["exact"] and not any(
                        e["name"] == "submit" for e in r["events"]
                    )
                    print(json.dumps(r), file=f, flush=True)
                    print(row["day"], name, r["exact"], len(r["events"]), r["output"])
                finally:
                    agent.session.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--weights", required=True, type=Path)
    run(p.parse_args())

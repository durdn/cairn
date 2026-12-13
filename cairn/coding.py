"""Eight public bounded edit requests in one stream. Grade offline after exit."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

from engine import Session


def public_tasks(zebench):
    sys.path.insert(0, str(zebench.resolve()))
    from zebench.bounded import build_prompt
    from zebench.models import load_bounded_tasks

    tasks = [t for t in load_bounded_tasks() if t.tier in ("S", "M")]
    if len(tasks) != 8 or sum(t.tier == "M" for t in tasks) != 4:
        raise ValueError("Expected the frozen four small and four medium tasks")
    return [(t, build_prompt(t)) for t in tasks]


def collect(engine, codec, ledger, zebench, output, emit):
    if ledger.mode not in ("fifo", "off"):
        raise ValueError("The code-only contract does not allow tool calls")
    session = Session(engine, codec, ledger, "Solve each edit independently. Follow the current output contract.")
    for task, prompt in public_tasks(zebench):
        # This is a multi-turn experiment. Never label it as a cold single-shot run.
        answer = session.ask(prompt, cap=4096, ticket=True)
        record = dict(task=task.id, tier=task.tier, question_hash=hashlib.sha256(prompt.encode()).hexdigest(),
                      turn=engine.turns[-1], retired=ledger.retired)
        with (output / (task.id + ".json")).open("x", encoding="utf-8") as file:
            json.dump(dict(record, answer=answer), file)
        emit(**record)
    emit(test="coding", commits=ledger.commits, retired=ledger.retired, edits=engine.edits)


def grade(zebench, imagestream, output):
    # Reuse the long-context study's grader. Keep all checker output out of generation.
    sys.path.insert(0, str(imagestream.resolve() / "research"))
    from qwen4_edits import grade as check

    rows = []
    for task, prompt in public_tasks(zebench):
        record = json.loads((output / (task.id + ".json")).read_text(encoding="utf-8"))
        if record["task"] != task.id or record["question_hash"] != hashlib.sha256(prompt.encode()).hexdigest():
            raise ValueError("Mismatched task or public question")
        answer = record.pop("answer")
        result = check(task, answer)
        rows.append(dict(record, answer_hash=hashlib.sha256(answer.encode()).hexdigest(), **result))
    print(json.dumps(dict(passed=sum(r["passed"] for r in rows), rows=rows)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--zebench", type=Path, default=Path(__file__).resolve().parents[2] / "zebench")
    parser.add_argument("--imagestream", type=Path, default=Path(__file__).resolve().parents[2] / "imagestream")
    args = parser.parse_args()
    # Pass only runtime paths and platform essentials to the offline checks.
    allowed = {"PATH", "PATHEXT", "SYSTEMROOT", "WINDIR", "COMSPEC", "TEMP", "TMP", "TMPDIR",
               "USERPROFILE", "HOME", "LOCALAPPDATA", "APPDATA", "LANG", "PYTHONUTF8"}
    for key in list(os.environ):
        if key.upper() not in allowed:
            del os.environ[key]
    grade(args.zebench, args.imagestream, args.output)

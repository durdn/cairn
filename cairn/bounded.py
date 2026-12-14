"""Cold Qwen4 Track A, using zebench's canonical prompts and independent checks."""
import argparse
from importlib.util import find_spec
import os
from pathlib import Path
import sys
import threading
import time

from pairs import ZB, read, require, save, fingerprint, sha
from pairs_verify import check_low
from engine import LOW_BUDGET, low_reply
from worker import guard_children, local

sys.path.insert(0, str(ZB))
from zebench.bounded import build_prompt, grade_bounded
from zebench.models import load_bounded_tasks


def compare(rows):
    by_id = {r["task_id"]: r for r in rows}
    previous = {}
    for pattern in ("bounded-http-basalt-*/run.json", "core-*/run.json"):
        for path in sorted((ZB / "results").glob(pattern)):
            run = read(path)
            same = [r for r in run["results"] if r["track"] == "bounded" and r["task_id"] in by_id]
            if (len(same) != len(by_id) or {r["task_id"] for r in same} != set(by_id)
                    or any(r["prompt_sha256"] != by_id[r["task_id"]]["prompt_sha256"] for r in same)):
                continue
            previous[path.parent.name] = dict(passed=sum(r["passed"] for r in same), mode=run["bounded_mode"])
    return previous


def collect(folder, task, effort):
    folder.mkdir()
    prompt = build_prompt(task)
    def trace(event, **fields):
        save(folder / (event + ".json"), fields)
    # Independent requests have no tool calls, memory directives or releasable history.
    original = os.environ.copy()
    try:
        with local("off", folder, threading.Event(), trace, effort=effort) as (engine, codec):
            segments = codec.encoder.encode([dict(role="user", content=prompt)], None,
                                            reasoning_effort=effort, add_generation_prompt=True)
            start = time.monotonic()
            ids = [i for s in segments for i in codec.tok.encode(s.text, parse_special=s.allow_special)]
            if effort == "low":
                tokens = []
                generated, turn = low_reply(engine, codec, ids, 16384, tokens.append)
                require(check_low(turn) == engine.rev, "low revision mismatch")
                require(len(generated) == turn["generated"] == len(tokens)+turn["reasoning"]+1,
                        "reasoning accounting mismatch")
            else:
                tokens = engine.append(ids, 8192)
                turn = engine.turns[-1]
            elapsed = time.monotonic() - start
            answer = codec.tok.decode(tokens[:-1] if tokens and tokens[-1] == codec.end else tokens)
            record = dict(answer=answer, task_id=task.id, model="cairn/qwen4-off", elapsed_s=elapsed, effort=effort,
                          usage=dict(prompt_tokens=len(ids), completion_tokens=turn["generated"],
                                     reasoning_tokens=turn.get("reasoning", 0)),
                          finish_reason=turn["finish"], prompt_sha256=sha(prompt.encode()))
            save(folder / "turn.json", turn)
            save(folder / "answer.json", record)
            require(not engine.edits and not engine.turns[0]["reused"], "expected cold turn")
    finally:
        os.environ.update(original)
    grade = grade_bounded(task, answer_record=read(folder / "answer.json"))
    save(folder / "grade.json", grade)
    require(not grade.get("timed_out") and not grade.get("grader_error"), "inspect bounded grader")
    print(task.id, grade["passed"], round(elapsed, 2), flush=True)
    return {k: grade[k] for k in ("task_id", "tier", "passed", "prompt_sha256", "truncated",
                                   "elapsed_s", "usage", "answer_sha256", "timed_out", "error") if k in grade}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--controls", type=Path, required=True)
    parser.add_argument("--effort", choices=("low", "off"), default="off")
    parser.add_argument("--repeats", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()
    guard_children()
    require(find_spec("polars") is not None, "Use the Python environment that passed the Kraken controls")
    controls = read(args.controls)
    tasks = load_bounded_tasks()
    require(len(tasks) == 10 and controls["all_valid"] and controls["valid_count"] == 20
            and {(r["task_id"], r["control"], r["passed"]) for r in controls["rows"]} ==
            {(t.id, kind, kind == "reference") for t in tasks for kind in ("parent", "reference")},
            "invalid bounded controls")
    args.out.mkdir(parents=True)
    save(args.out / "plan.json", dict(revisions=fingerprint(), controls=sha(args.controls.read_bytes()),
                                      runner=sha(Path(__file__).read_bytes()), effort=args.effort, seed=42,
                                      cap=16384 if args.effort == "low" else 8192,
                                      reasoning_budget=LOW_BUDGET if args.effort == "low" else 0,
                                      repeats=args.repeats, tasks=[t.id for t in tasks]))
    for trial in range(1, args.repeats+1):
        folder = args.out / str(trial)
        folder.mkdir()
        rows = [collect(folder / t.id, t, args.effort) for t in tasks if t.tier in ("S", "M")]
        if sum(r["passed"] for r in rows if r["tier"] == "M") >= 2:
            rows.extend(collect(folder / t.id, t, args.effort) for t in tasks if t.tier == "H")
        save(folder / "summary.json", dict(passed=sum(r["passed"] for r in rows), tasks=rows,
                                           previous=compare(rows)))


if __name__ == "__main__":
    main()

"""A sixteen-day handoff, with one uninterrupted native KV session per arm."""

import argparse
from pathlib import Path
import json
import re
import time

import mlx.core as mx

from zap.action_lora import install
from zap.chat import Chat
from zap.evidence_policy import EvidencePolicy
from zap.service import local_loader
from zap.session import Session
from .action_train import OUT, SCHEMA
from .core import RUNTIME
from .daily_desk import load_adapter
from .desk_coach import DeskCoach
from .hardening_run import persist
from .performance_cases import HEAD, OUT as PERFORMANCE
from .shift_cases import shift_cases


def dispatch_days(engine, coach, arm, days=16):
    evidence = EvidencePolicy(engine, HEAD, PERFORMANCE / "line-ranker.json")
    session = Session(engine, None, limit=180224, ttl=3600)
    chat = Chat(session, engine.tokenizer, coach, evidence)
    messages = [{"role": "system", "content": "target length: med"}]
    histories = []
    archived = {}
    closed = set()
    for day, case in enumerate(shift_cases(days)):
        files = case.files
        archived.update(case.updates)
        expected = case.expected
        probe = len(expected) == 3
        messages.append({"role": "user", "content": case.prompt})
        log = []
        final = ""
        before = chat.model_zap_commits
        start = time.monotonic()
        for _ in range(11):
            ans, finish, usage = chat.complete(
                messages, [SCHEMA], "low", 4096, 0.0, 1.0, lambda: False
            )
            calls = ans.get("tool_calls", [])
            if ans.get("content") or calls:
                messages.append(ans)
            entry = {
                "finish": finish,
                "live": len(session.tokens),
                "input": usage["prompt_tokens"],
                "output": usage["completion_tokens"],
                "zaps": chat.model_zap_commits,
                "paths": [],
            }
            log.append(entry)
            if not calls:
                final = ans.get("content", "")
                break
            for call in calls:
                raw_path = json.loads(call["function"]["arguments"]).get("path")
                path = raw_path.removeprefix("./") if isinstance(raw_path, str) else ""
                entry["paths"].append(path)
                if path in closed:
                    val = "This single-issue ticket has closed."
                else:
                    val = files.get(
                        path, archived.get(path, "No record. See the current register.")
                    )
                    if path.startswith("load-") and path in files:
                        closed.add(path)
                messages.append(
                    {"role": "tool", "tool_call_id": call["id"], "content": val}
                )
        answer = [
            s.upper() for s in re.findall(r"\b(?:CK|RV)-[A-Z0-9]{6}\b", final, re.I)
        ]
        visited = [p for e in log for p in e["paths"]]
        row = {
            "day": day + 1,
            "answer": final,
            "expected": expected,
            "reported_codes": answer,
            "primary": bool(answer) and answer[0] == expected[0],
            "exact": answer == expected,
            "old_tag": len(answer) > 1 and answer[1] == expected[1] if probe else None,
            "current": len(answer) > 2 and answer[2] == expected[2] if probe else None,
            "ticket_opened": case.ticket in visited,
            "reread_current": case.manifest in visited if probe else None,
            "calls": len(visited),
            "zaps": chat.model_zap_commits - before,
            "seconds": round(time.monotonic() - start, 2),
            "live": len(session.tokens),
            "retired": session.retired_tokens,
            "steps": log,
        }
        histories.append(row)
        print(
            arm, "day", day + 1, row["primary"], row["exact"], row["live"], flush=True
        )
    session.close()
    mx.clear_cache()
    return {"arm": arm, "days": histories}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    out = parser.parse_args().out
    engine = local_loader(RUNTIME, None)
    mx.set_cache_limit(1024**3)
    selected = json.loads((out / "selection.json").read_text())["candidate"]
    coach = DeskCoach(engine, load_adapter(PERFORMANCE.parent / "focused-desk"))
    path = out / "sixteen-days.jsonl"
    done = (
        {json.loads(line)["arm"] for line in path.read_text().splitlines()}
        if path.exists()
        else set()
    )
    for arm in ("current", selected):
        if arm in done:
            continue
        if arm != "current":
            install(
                engine.model,
                engine.tokenizer,
                out / ("action-lora.npz" if arm == "full" else "action-lora-half.npz"),
            )
        persist(path, dispatch_days(engine, coach, arm))

"""Matched native tool loops with a frozen web configuration, real KV and no user Zap cues."""

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from zap.action_lora import install
from zap.chat import Chat
from zap.evidence_policy import EvidencePolicy
from zap.service import local_loader
from zap.session import Session
from .action_train import OUT, SCHEMA
from .core import RUNTIME
from .daily_desk import load_adapter
from .desk_coach import DeskCoach
from .performance_cases import HEAD, OUT as PERFORMANCE
from .work_orders import DEV, HELD, Order, crossover_job
from .workshop import JOBS, Workshop

SUBMIT = {
    "type": "function",
    "function": {
        "name": "submit",
        "description": "File or correct one station clearance.",
        "parameters": {
            "type": "object",
            "properties": {
                "station": {"type": "integer"},
                "clearance": {"type": "string"},
            },
            "required": ["station", "clearance"],
        },
    },
}


class NoResultReminder(Chat):
    def _memory_notice(self, inputs):
        return ""


def run(
    engine,
    job,
    arm,
    coach,
    out,
    phase,
    observer=None,
    reminders=True,
    *,
    order=None,
    guidance="",
    chat_type=None,
):
    if order is None:
        order = Workshop(job) if job in JOBS else Order(job)
    policy = EvidencePolicy(engine, HEAD, PERFORMANCE / "line-ranker.json")
    session = Session(engine, None, limit=180224, ttl=3600)
    chat_class = chat_type or (Chat if reminders else NoResultReminder)
    chat = chat_class(session, engine.tokenizer, coach, policy)
    messages = [
        {
            "role": "system",
            "content": f"target length: {job.target}"
            + ("\n" + guidance if guidance else ""),
        },
        {"role": "user", "content": order.prompt},
    ]
    tools = [SCHEMA, *getattr(order, "tools", [SUBMIT] if job.file_changes else [])]
    steps, calls, receipts = [], [], {}
    premature = []
    clock = time.monotonic()

    def turn(part, limit):
        for _ in range(limit):
            if observer is not None:
                observer.begin(chat, order, part)
            answer, finish, usage = chat.complete(
                messages, tools, job.effort, 4096, 0.0, 1.0, lambda: False
            )
            external = answer.get("tool_calls", [])
            text = answer.get("content", "")
            if text or external:
                messages.append(answer)
            # A result's label is assigned when the subsequent request commits it.
            by_group = {
                b.group: b for b in session.blocks.values() if b.kind == "tool_result"
            }
            for call_id, path in list(receipts.items()):
                b = by_group.get(call_id)
                if (
                    b
                    and path in order.single
                    and not b.spans
                    and order.blind_tags[path] not in order.reads
                ):
                    if path not in premature:
                        premature.append(path)
            steps.append(
                {
                    "part": part,
                    "finish": finish,
                    "input": usage["prompt_tokens"],
                    "output": usage["completion_tokens"],
                    "live": len(session.tokens),
                    "retired": session.retired_tokens,
                    "requests": chat.model_zap_requests,
                    "commits": chat.model_zap_commits,
                    "source_removed": chat.model_zap_tool_result_tokens,
                }
            )
            if not external:
                return text, finish
            for call in external:
                name = call["function"]["name"]
                args = json.loads(call["function"]["arguments"])
                response = order.call(name, args)
                raw_path = args.get("path") if name == "read" else None
                path = raw_path if isinstance(raw_path, str) else ""
                if path:
                    receipts[call["id"]] = path.removeprefix("./")
                calls.append(
                    {
                        "part": part,
                        "name": name,
                        "path": path,
                        "error": response.startswith(
                            (
                                "No file",
                                "Invalid entry",
                                "Unknown call",
                                "This one-time table has already closed",
                            )
                        ),
                    }
                )
                messages.append(
                    {"role": "tool", "tool_call_id": call["id"], "content": response}
                )
        return "", "step_limit"

    allowance = (
        5 * job.stages + 9
        if isinstance(order, Workshop)
        else 2 * (job.stages + len(order.tickets) + job.stages * job.file_changes) + 9
    )
    main, finish = turn("work", allowance)
    first_finish = finish
    first_score = order.score(main)
    continuations = 0
    while (
        finish == "length"
        and continuations < 2
        and sum(s["part"] == "work" for s in steps) < allowance
    ):
        continuations += 1
        messages.append(
            {
                "role": "user",
                "content": "Continue the existing work order from the current files and "
                "completed actions. Take the next concrete step, or deliver the result if finished.",
            }
        )
        main, finish = turn("work", allowance - sum(s["part"] == "work" for s in steps))
    score = order.score(main)
    work_notice_count = len(getattr(chat, "notice_log", []))
    # Controlled loss on one half of the seeds. Only remove the original first report
    # if its KV still exists. The model can still use its own notes or reopen a source.
    forced = job.seed % 4 == 1
    removed = 0
    if forced:
        ids = [
            b.id
            for b in session.blocks.values()
            if b.spans
            and b.kind == "tool_result"
            and receipts.get(b.group) == order.first
        ]
        if ids:
            removed = chat.zap(session.epoch, f"fixture-{session.epoch}", ids)[
                "tokens_removed"
            ]
    reads_before = len(order.reads)
    messages.append({"role": "user", "content": order.change_shift()})
    audit, af = turn("handoff", 12)
    result = {
        "job": job.name,
        "arm": arm,
        "phase": phase,
        "target": job.target,
        "effort": job.effort,
        "stages": job.stages,
        "main": score,
        "finish": finish,
        "first_finish": first_finish,
        "first_score": first_score,
        "continuations": continuations,
        "audit": order.audit_score(audit),
        "audit_finish": af,
        "audit_reads": order.reads[reads_before:],
        "reopened_current": order.index[order.rev_key] in order.reads[reads_before:],
        "catalog_used": "catalog.txt" in order.reads[reads_before:],
        "early_archive_loss": len(premature),
        "archive_tables": len(order.single),
        "forced_loss_arm": forced,
        "forced_tokens": removed,
        "seconds": round(time.monotonic() - clock, 2),
        "steps": steps,
        "calls": calls,
        "priority": job.priority,
        "reminders": reminders,
        "main_answer": main,
        "audit_answer": audit,
    }
    if hasattr(chat, "notice_log"):
        result["notices"] = chat.notice_log
        result["work_notice_count"] = work_notice_count
    session.close()
    mx.clear_cache()
    return result


def summary(r):
    if "error" in r:
        return (0, 0, 0, -1.0, 0)
    s = [v for v in r["steps"] if v["part"] == "work"]
    target = {"low": 8192, "med": 32768, "high": 131072}[r["target"]]
    # Quality has priority. Working-memory cost only breaks quality ties.
    tail = s[len(s) // 2 :]
    pressure = sum(abs(np.log2(max(v["live"], 1) / target)) for v in tail) / max(
        1, len(tail)
    )
    redundant = sum(v["error"] for v in r["calls"])
    return (
        int(r["main"]["exact"]),
        sum(r["audit"]["fields"]),
        -r["early_archive_loss"],
        -pressure,
        -redundant,
    )


def persist(path, row):
    with path.open("a") as f:
        f.write(json.dumps(row, separators=(",", ":")) + "\n")
        f.flush()


def main(out, section):
    engine = local_loader(RUNTIME, None)
    original = engine.model.lm_head
    mx.set_cache_limit(1024**3)
    coach = DeskCoach(engine, load_adapter(PERFORMANCE.parent / "focused-desk"))
    path = out / "work-orders.jsonl"
    rows = (
        [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []
    )
    with np.load(out / "action-lora.npz", allow_pickle=False) as f:
        weights = {k: f[k] for k in f.files}
    np.savez_compressed(
        out / "action-lora-half.npz", **{**weights, "b": weights["b"] * 0.5}
    )

    def pair(job, arm, phase, reminders=True):
        if any(
            (r["job"], r["arm"], r["phase"]) == (job.name, arm, phase) for r in rows
        ):
            return
        engine.model.lm_head = original
        if arm != "current":
            install(
                engine.model,
                engine.tokenizer,
                out / ("action-lora.npz" if arm == "full" else "action-lora-half.npz"),
            )
        print("starting", phase, job.name, arm, flush=True)
        row = run(engine, job, arm, coach, out, phase, reminders=reminders)
        persist(path, row)
        rows.append(row)
        print(
            "finished",
            job.name,
            arm,
            row["main"],
            row["audit"],
            len(row["steps"]),
            flush=True,
        )

    if section in ("all", "development"):
        for i, job in enumerate(DEV):
            for arm in (
                ("current", "half", "full") if i == 0 else ("full", "half", "current")
            ):
                pair(job, arm, "development")

    def aggregate(arm):
        return tuple(
            np.array(
                [
                    summary(r)
                    for r in rows
                    if r["phase"] == "development" and r["arm"] == arm
                ]
            ).sum(axis=0)
        )

    if section in ("all", "development"):
        chosen = max(("half", "full"), key=aggregate)
        (out / "selection.json").write_text(
            json.dumps(
                {
                    "candidate": chosen,
                    "development": {
                        arm: aggregate(arm) for arm in ("half", "full", "current")
                    },
                },
                indent=2,
            )
            + "\n"
        )
    else:
        chosen = json.loads((out / "selection.json").read_text())["candidate"]
    if section in ("all", "held-out"):
        for i, job in enumerate([*HELD, *JOBS]):
            for arm in ("current", chosen) if i % 2 == 0 else (chosen, "current"):
                pair(job, arm, "held-out")
    if section in ("all", "crossover"):
        for priority in (False, True):
            for reminders in (False, True):
                job = crossover_job(priority)
                phase = f"cross-{int(priority)}-{int(reminders)}"
                for arm in (
                    ("current", chosen)
                    if priority == reminders
                    else (chosen, "current")
                ):
                    pair(job, arm, phase, reminders)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument(
        "--section",
        choices=("all", "development", "held-out", "crossover"),
        default="all",
    )
    cfg = ap.parse_args()
    main(cfg.out, cfg.section)

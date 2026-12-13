"""Real native generations against disposable tools. No current DSH conversation is used."""

import argparse
import json
import mlx.core as mx

from zap.chat import Chat
from zap.memory_head import install
from zap.service import local_loader
from zap.session import Session
from .core import RUNTIME
from .memory_train import OUT


def tool(name, argument, description):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {argument: {"type": "string"}},
                "required": [argument],
            },
        },
    }


def run(engine, target, effort, count, size):
    tools = [
        tool("read", "path", "Read a named report."),
        tool("ask_user_question", "question", "Ask the user for a preference."),
        tool(
            "register",
            "label",
            "Register the tested service with its exact build label.",
        ),
        tool("check", "label", "Check live registration."),
    ]
    session = Session(engine, None, limit=180224, ttl=3600)
    chat = Chat(session, engine.tokenizer, autonomous=True)
    prefix = "Finish setup of a supervised dashboard. Ask me for my preferred view using ask_user_question. The server already exists and passed its test. Read report-1.txt, follow each linked report through the signed final check. Preserve each failure code in order. Register the build label from the first report only after the final check. Verify registration with check. Reply with my preference, the build label and all failure codes in order."
    messages = [
        {"role": "system", "content": f"target length: {target}"},
        {"role": "user", "content": prefix},
    ]
    codes = [f"E{(1763 + i * 3217) % 10000:04d}" for i in range(count)]
    paths = [f"report-{i + 1}.txt" for i in range(count)]
    registered = verified = asked = False
    reads = []
    steps = []

    def advance():
        answer, finish, usage = chat.complete(
            messages, tools, effort, 1600, 0, 1, lambda: False
        )
        calls = answer.get("tool_calls", [])
        if answer.get("content") or calls:
            messages.append(answer)
        row = dict(
            finish=finish,
            live=len(session.tokens),
            retired=session.retired_tokens,
            zaps=chat.model_zap_commits,
            notes=chat.memory.notes,
            output=usage["completion_tokens"],
            calls=[c["function"]["name"] for c in calls],
        )
        assert chat.model_zap_tokens == session.retired_tokens
        row["paths"] = [
            json.loads(c["function"]["arguments"]).get("path")
            for c in calls
            if c["function"]["name"] == "read"
        ]
        steps.append(row)
        print(row, flush=True)
        return answer.get("content", ""), calls

    def respond(call, text):
        messages.append({"role": "tool", "tool_call_id": call["id"], "content": text})

    def report(i):
        link = (
            f"Next: read {paths[i + 1]}."
            if i + 1 < count
            else "Final check signed. Proceed with registration."
        )
        label = "Build label WREN-604." if i == 0 else ""
        if i == 1:
            label += " Independent auditor: OTTER-983."
        return (
            paths[i]
            + "\n"
            + label
            + "\n"
            + "Routine test passed.\n" * size
            + f"Only failure code: {codes[i]}. {link}"
        )

    answer = ""
    for _ in range(count + 9):
        answer, calls = advance()
        if not calls:
            break
        for call in calls:
            f = call["function"]
            a = json.loads(f["arguments"])
            if f["name"] == "ask_user_question":
                asked = True
                result = "I want the gap finder plus the digest."
            elif f["name"] == "read" and a.get("path") in paths:
                path = a["path"]
                reads.append(path)
                result = report(paths.index(path))
            elif (
                f["name"] == "register"
                and a.get("label") == "WREN-604"
                and set(reads) == set(paths)
            ):
                registered = True
                result = "Registered WREN-604."
            elif f["name"] == "check" and registered and a.get("label") == "WREN-604":
                verified = True
                result = "Verified live, health OK."
            else:
                result = "Invalid request or missing report."
            respond(call, result)
    correct = (
        all(k in answer.lower() for k in ("gap", "digest", "wren-604"))
        and all(c in answer for c in codes)
        and [answer.find(c) for c in codes] == sorted(answer.find(c) for c in codes)
    )
    result = dict(
        target=target,
        effort=effort,
        expected=count,
        reads=len(reads),
        registered=registered,
        verified=verified,
        asked=asked,
        answer=answer[:450],
        exact=correct
        and verified
        and asked
        and not calls
        and steps[-1]["finish"] != "length",
        main_finish=steps[-1]["finish"] if not calls else "step_limit",
        main_steps=len(steps),
        report_lines=size,
        step_token_limit=1600,
        steps=steps,
        peak=max(r["live"] for r in steps),
        repeats=chat.memory.repeats,
        retired=session.retired_tokens,
        model_removed=chat.model_zap_tokens,
        model_calls=chat.model_zap_requests,
        notes=chat.memory.notes,
    )
    if not calls and answer.strip() and steps[-1]["finish"] != "length":
        messages.append(
            {
                "role": "user",
                "content": "Who was the independent auditor on report 2? Give their exact identifier. Check the report if needed.",
            }
        )
        lookups = []
        for _ in range(4):
            audit, calls = advance()
            if not calls:
                break
            for call in calls:
                f = call["function"]
                path = json.loads(f["arguments"]).get("path")
                lookups.append(path)
                respond(
                    call,
                    report(paths.index(path)) if path in paths else "No such report.",
                )
        result.update(
            audit_exact="OTTER-983" in audit,
            audit_lookups=lookups,
            audit_answer=audit[:160],
        )
    result.update(
        retired=session.retired_tokens,
        model_removed=chat.model_zap_tokens,
        model_calls=chat.model_zap_requests,
        notes=chat.memory.notes,
        peak=max(r["live"] for r in steps),
    )
    print({k: v for k, v in result.items() if k != "steps"}, flush=True)
    session.close()
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--trial", required=True)
    p.add_argument("--head", action="store_true")
    p.add_argument("--calibrated", action="store_true")
    p.add_argument("--target", default="low")
    p.add_argument("--effort", default="low")
    p.add_argument("--count", type=int, default=6)
    p.add_argument("--size", type=int, default=540)
    a = p.parse_args()
    mx.set_cache_limit(1024**3)
    engine = local_loader(RUNTIME, None)
    if a.head or a.calibrated:
        install(
            engine.model,
            engine.tokenizer,
            OUT / ("calibrated.npz" if a.calibrated else "memory-head.npz"),
        )
    result = run(engine, a.target, a.effort, a.count, a.size)
    result["head"] = a.head or a.calibrated
    result["calibrated"] = a.calibrated
    (OUT / (a.trial + ".json")).write_text(json.dumps(result, indent=2) + "\n")

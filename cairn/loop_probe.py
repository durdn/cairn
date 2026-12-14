"""Reproduce the first six public turns of low pair 9. Never dispatch a proposed tool."""
import argparse
import json
from pathlib import Path
import threading
from types import SimpleNamespace

from bridge import Bridge, Reply, digest
from pairs import ENGINE, load_plan, save
from pairs_verify import lines, read, require, sha, trace_stats
from stalls import verified
from worker import Codec, PACK, RUNTIME, guard_children, local


TASK = "character-creation-e8ab850a"
PLAN = "9d044b064c3a558a3e34d1a1b704c643b929028608d1744ea16d34133c9c1431"


def source(study):
    require(sha((study / "plan.json").read_bytes()) == PLAN, "expected the low study")
    _, pin = load_plan(study)
    folder = study / "pairs" / TASK
    row = read(folder / "verified.json")["B"]
    session, = (folder / "B/pi/sessions").rglob("*.jsonl")
    entries = verified(session, row["session_sha256"])
    events = verified(folder / "B/worker/trace.jsonl", row["trace_sha256"])
    turns = events[1:8]
    require(len(turns) == 7 and all(t["event"] == "turn" and not t["private"] for t in turns),
            "unexpected release or pressure before the loop")
    messages = [e["message"] for e in entries if "message" in e]
    system, user = messages[:2]
    require(system["role"] == "system" and user["role"] == "user", "unexpected Pi opening")
    text = "\n\n".join(filter(None, [system["content"], *system["sections"].values()]))
    tools = [dict(type="function", function={k: tool[k] for k in ("name", "description", "parameters")})
             for tool in system["toolsAdded"]]
    req = dict(system=text, tools=tools, messages=[dict(role="user", content=content(user))],
               max_tokens=16384, effort="low", reasoning_budget=4096)
    calls = [[b for b in m["content"] if b["type"] == "toolCall"]
             for m in messages if m["role"] == "assistant"][:7]
    results = {m["toolCallId"]: m for m in messages if m["role"] == "toolResult"}
    require(all(b["name"] in ("read", "bash") for batch in calls for b in batch), "wrong fixture")
    return pin["engine"], req, turns, calls, results


def content(message):
    require(all(b["type"] == "text" for b in message["content"]), "expected text fixture")
    return "\n".join(b["text"] for b in message["content"])


class Probe(Bridge):
    def append(self, fresh, *args, **kwargs):
        answer, message, turn = super().append(fresh, *args, **kwargs)
        # Compare actual inputs and generated IDs between treatments without saving text or IDs.
        self.trace("tokens", prompt=digest(fresh), picks=digest(answer))
        return answer, message, turn


def public_prefix(bridge, req, calls, results):
    """Alternative cold probe. Supply the visible exchanges with empty reasoning blocks."""
    ids = bridge.aligned(bridge.encode([dict(role="system", content=req["system"])], req["tools"], first=True))
    ids += bridge.aligned(bridge.encode(req["messages"]))
    for i, batch in enumerate(calls[:6]):
        bridge.calls = [dict(id=b["id"], type="function", function=dict(
            name=b["name"], arguments=json.dumps(b["arguments"], ensure_ascii=False))) for b in batch]
        ids += bridge.aligned(bridge.encode([dict(role="assistant", content="", tool_calls=bridge.calls)]))
        observations = []
        for b in batch:
            saved = results[b["id"]]
            observations.append(dict(role="tool", tool_call_id=b["id"], content=content(saved),
                                     observation=[saved["isError"], saved["content"]]))
        ids += bridge.aligned(bridge.encode(observations))
        warning = bridge.warning(observations, [])
        require(bool(warning) == (bool(bridge.guard) and i == 5), "unexpected fixture trigger")
    return ids, warning


def prediction(trace, actions, batch, text):
    expected = [(b["name"], b["arguments"]) for b in batch]
    repeats = [a == expected[0] for a in actions]
    trace("prediction", original_batch=actions == expected, repeats=sum(repeats),
          other_calls=[a[0] for a, repeated in zip(actions, repeats) if not repeated], has_text=bool(text))


def next_action(bridge, req, calls, results, prefill):
    if prefill:
        prefix, notice = public_prefix(bridge, req, calls, results)
        parser = Reply(bridge.codec, req["tools"], lambda _: None)
        _, reply, _ = bridge.append(prefix + notice + bridge.gen, 16384, False, parser)
        return reply
    for i, batch in enumerate(calls[:6]):
        reply = bridge.receive(req, lambda _: None)["message"]
        actual = reply.get("tool_calls", [])
        require(actions(reply) == [(b["name"], b["arguments"]) for b in batch] and not reply["content"],
                f"diverged before turn 7 at turn {i+1}")
        req["messages"].append(reply)
        for call, old in zip(actual, batch, strict=True):
            saved = results[old["id"]]
            req["messages"].append(dict(role="tool", tool_call_id=call["id"], content=content(saved),
                                        observation=[saved["isError"], saved["content"]]))
    return bridge.receive(req, lambda _: None)["message"]


def actions(reply):
    return [(c["function"]["name"], json.loads(c["function"]["arguments"]))
            for c in reply.get("tool_calls", [])]


def run(study, out, treatment, *, prefill):
    require(treatment in ("guard", "confirm"), "unexpected probe treatment")
    binary, req, _, calls, results = source(study)
    require(binary == sha(ENGINE.read_bytes()), "different engine")
    out.mkdir(parents=True)
    with (out / "trace.jsonl").open("x", encoding="utf-8") as file:
        def trace(event, **fields):
            print(json.dumps(dict(event=event, **fields)), file=file, flush=True)

        with local("confirm", out, threading.Event(), trace, effort="low", pilot=treatment) as (engine, codec):
            bridge = Probe(engine, codec, "confirm", trace, effort="low", guard=treatment == "guard")
            reply = next_action(bridge, req, calls, results, prefill)
            prediction(trace, actions(reply), calls[6], reply["content"])
        require(engine.process.poll() is not None, "engine still running")
        trace("close", reason="normal")


def check(study, out, prefill=False):
    binary, req, original, calls, results = source(study)
    prefixes, report = [], {}
    if prefill:
        codec = Codec(RUNTIME, PACK)
    for treatment in ("confirm", "guard"):
        events = list(lines(out / treatment / "trace.jsonl"))
        trace_stats([e for e in events if e["event"] not in ("tokens", "prediction")],
                    "confirm", binary, False, "low", pilot=treatment)
        turns = [e for e in events if e["event"] == "turn"]
        tokens = [e for e in events if e["event"] == "tokens"]
        require(len(tokens) == len(turns) == (1 if prefill else 7)
                and all(not e["private"] for e in turns), "wrong probe length")
        if prefill:
            bridge = Bridge(SimpleNamespace(context=262144), codec, "confirm",
                            lambda *a, **k: None, effort="low", guard=treatment == "guard")
            prefix, notice = public_prefix(bridge, req, calls, results)
            require(tokens[0]["prompt"] == digest(prefix + notice + bridge.gen), "wrong prefilled prompt")
            prefixes.append(digest(prefix))
            base_length = len(prefix) + len(bridge.gen)
        else:
            prefixes.append(tokens[:6])
            base_length = original[-1]["read"]
        for a, b in zip(turns[:-1], original[:6]):
            require(all(a[k] == b[k] for k in ("read", "reused", "reasoning", "generated", "live")),
                    "first six receipts differ from the original")
        extra = 0
        warnings = [e for e in events if e["event"] == "warning"]
        if treatment == "guard":
            warning, = warnings
            require(warning["period"] == 1 and events.index(warning) == events.index(turns[-1])-1,
                    "wrong warning boundary")
            extra = warning["tokens"]
        require(len(warnings) == int(treatment == "guard") and turns[-1]["read"] == base_length + extra,
                "wrong final suffix")
        action, = [e for e in events if e["event"] == "prediction"]
        report[treatment] = dict(action, extra=extra, reasoning=turns[-1]["reasoning"])
    require(prefixes[0] == prefixes[1], "the two probes reached different states")
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--gpu-released", action="store_true")
    cli.add_argument("--prefill", action="store_true", help="cold prompt with six public exchanges")
    args = cli.parse_args()
    if args.gpu_released:
        guard_children()
        args.out.mkdir(parents=True)
        for treatment in ("confirm", "guard"):
            run(args.study, args.out / treatment, treatment, prefill=args.prefill)
        save(args.out / "actions.json", check(args.study, args.out, args.prefill))
    result = check(args.study, args.out, args.prefill)
    require(read(args.out / "actions.json") == result, "actions changed")
    print(json.dumps(result, indent=2))

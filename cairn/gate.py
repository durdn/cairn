"""Synthetic tool boundaries. No grading material or historical transcripts enter the worker."""
import argparse
import json
from pathlib import Path
import threading

from bridge import Bridge
from worker import guard_children, local

SYSTEM = ("You are a filesystem tool executor. When asked to read or write, output ONLY the requested "
          "tool calls immediately, with no prose or acknowledgement. Emit all requested calls together. "
          "Use the exact paths, without adding any extension. Never invent file contents.")
TOOLS = [dict(type="function", function=dict(name=name, description=description,
               parameters=dict(type="object", required=keys, properties={k: dict(type="string") for k in keys})))
         for name, description, keys in [
             ("read", "Read a file by path.", ["path"]),
             ("write", "Save content at path.", ["path", "content"])]]


class Fixture(Bridge):
    """Prefill only the opening parallel read pair. No facts, decision or write are supplied."""
    def append(self, fresh, cap, private, reply=None):
        opening_turn = self.engine.rev == 0
        if opening_turn:
            batch = [dict(id=path, function=dict(name="read", arguments=dict(path=path)))
                     for path in ("north", "south")]
            ids = self.encode([dict(role="assistant", content="", tool_calls=batch)])
            if ids[:len(self.gen)] != self.gen or ids[-2:] != [self.codec.end, self.codec.newline]:
                raise RuntimeError("Unexpected Qwen assistant template")
            opening = ids[len(self.gen):-2]
            if self.effort == "low" and opening[:1] != self.codec.tok.encode("</think>", parse_special=True):
                raise RuntimeError("Expected empty reasoning before synthetic calls")
            for token in opening[1:] if self.effort == "low" else opening:
                reply.token(token)
            self.gen.extend(opening)
            fresh += opening
        return super().append(fresh, cap, private, reply, prefilled=opening_turn)

    def record_reply(self, prefix, answer, private=False):
        super().record_reply(prefix, answer, private)
        if self.engine.rev == 1:
            self.gen = self.encode([], generation=True)


def exercise(engine, codec, mode, trace, folder, effort="off"):
    bridge = Fixture(engine, codec, mode, trace, effort=effort)
    messages = []
    writes = []
    req = dict(system=SYSTEM, tools=TOOLS, messages=messages, max_tokens=256)
    if effort == "low":
        req.update(effort="low", reasoning_budget=4096, max_tokens=16384)

    def ask(instruction, paths):
        messages.append(dict(role="user", content=instruction))
        chunks = []
        answer = bridge.receive(req, chunks.append)["message"]
        if "".join(chunks) != answer["content"]:
            raise RuntimeError("Stream differed from result")
        calls = answer.get("tool_calls", [])
        if sorted(json.loads(c["function"]["arguments"])["path"] for c in calls) != sorted(paths):
            raise RuntimeError(f"Unexpected synthetic calls {answer}")
        if len(set(c["id"] for c in calls)) != len(paths):
            raise RuntimeError("Bad IDs")
        if paths == ["result.txt"]:
            rev = engine.rev
            try:
                bridge.receive(req, chunks.append)
            except ValueError as exc:
                if "already issued" not in str(exc):
                    raise
            else:
                raise RuntimeError("Duplicate write returned")
            if rev != engine.rev:
                raise RuntimeError("Retry mutated cache")
        messages.append(answer)
        for c in reversed(calls):
            name = c["function"]["name"]
            args = json.loads(c["function"]["arguments"])
            path = args["path"]
            if name == "write" and path == "result.txt":
                writes.append(args["content"].strip())
                with (folder / path).open("x", encoding="utf-8") as file:
                    file.write(args["content"])
                text = "Saved."
            elif name == "read" and path != "result.txt":
                text = sources[path]
            else:
                raise RuntimeError("Unexpected synthetic action")
            messages.append(dict(role="tool", tool_call_id=c["id"], content=text))
        return answer["content"]

    sources = {"north": "One-time source. North code is JASPER.",
               "south": "One-time source. South code is VIOLET.",
               "archive": "".join(f"Recovered row {i:05d}: green.\n" for i in range(4300)),
               "status": "Ready."}
    ask('Call read(path="north") and read(path="south") in parallel. Return exactly two tool calls.',
        ["north", "south"])
    ask("Now call read once for archive. Do not write yet.", ["archive"])
    ask("The archive is processed. Call read once for status. Do not write yet.", ["status"])
    ask("Now call write once for result.txt. Its content must be the north code, a space, then the south code. "
        "Use the two original codes, no labels, no quotes.", ["result.txt"])
    ask("Reply with just OK.", [])
    if writes != ["JASPER VIOLET"]:
        raise RuntimeError(f"Lost dependencies: {writes}")
    if bool(engine.edits) != (mode in ("confirm", "silent")):
        raise RuntimeError("Missing or unexpected edit")
    trace("verified", writes=len(writes), retired=bridge.ledger.retired, rev=engine.rev)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--effort", choices=("low", "off"), default="off")
    parser.add_argument("--silent", action="store_true", help="also qualify the silent eviction pilot")
    args = parser.parse_args()
    if args.silent and args.effort != "low":
        parser.error("--silent requires --effort low")
    guard_children()
    for mode in (("off", "confirm", "silent") if args.silent else ("off", "confirm")):
        folder = args.out / mode
        folder.mkdir(parents=True)
        with (folder / "trace.jsonl").open("x", encoding="utf-8") as file:
            def trace(event, **fields):
                print(json.dumps(dict(event=event, **fields)), file=file, flush=True)
                if event in ("verified", "decision", "edit", "turn"):
                    print(mode, event, fields, flush=True)
            with local(mode, folder, threading.Event(), trace, parity=True, effort=args.effort) as (engine, codec):
                exercise(engine, codec, mode, trace, folder, args.effort)


if __name__ == "__main__":
    main()

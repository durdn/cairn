"""Synthetic tool boundaries. No grading material or historical transcripts enter the worker."""
import argparse
import json
from pathlib import Path
import threading

from bridge import Bridge
from worker import guard_children, local

SYSTEM = ("You are testing a tiny filesystem. Follow the newest instruction exactly. "
          "Call functions with the requested arguments. Never invent file contents.")
TOOLS = [dict(type="function", function=dict(name=name, description=description,
               parameters=dict(type="object", required=keys, properties={k: dict(type="string") for k in keys})))
         for name, description, keys in [
             ("read", "Read a file by path.", ["path"]),
             ("write", "Save content at path.", ["path", "content"])]]


def exercise(engine, codec, mode, trace, folder):
    bridge = Bridge(engine, codec, mode, trace)
    messages = []
    writes = []
    req = dict(system=SYSTEM, tools=TOOLS, messages=messages, max_tokens=256)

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
    ask("Call read twice in this response, for north and south. Remember both codes until I ask for a write.",
        ["north", "south"])
    ask("Now call read once for archive. Do not write yet.", ["archive"])
    ask("The archive is processed. Call read once for status. Do not write yet.", ["status"])
    ask("Now call write once for result.txt. Its content must be the north code, a space, then the south code. "
        "Use the two original codes, no labels, no quotes.", ["result.txt"])
    ask("Reply with just OK.", [])
    if writes != ["JASPER VIOLET"]:
        raise RuntimeError(f"Lost dependencies: {writes}")
    if bool(engine.edits) != (mode == "confirm"):
        raise RuntimeError("Missing or unexpected edit")
    trace("verified", writes=len(writes), retired=bridge.ledger.retired, rev=engine.rev)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    guard_children()
    for mode in ("off", "confirm"):
        folder = args.out / mode
        folder.mkdir(parents=True)
        with (folder / "trace.jsonl").open("x", encoding="utf-8") as file:
            def trace(event, **fields):
                print(json.dumps(dict(event=event, **fields)), file=file, flush=True)
                if event in ("verified", "decision", "edit", "turn"):
                    print(mode, event, fields, flush=True)
            with local(mode, folder, threading.Event(), trace, parity=True) as (engine, codec):
                exercise(engine, codec, mode, trace, folder)


if __name__ == "__main__":
    main()

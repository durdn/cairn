"""CPU-only Cairn protocol peer. No engine, lease or application imports."""
import json
import os
from pathlib import Path
import sys
import time


def emit(event, **fields):
    print(json.dumps(dict(event=event, **fields), ensure_ascii=False))


assert sys.argv[1:] == ["--mode", os.environ["CAIRN_ARM"]]
assert sys.dont_write_bytecode and sys.stdout.write_through
log = Path(os.environ["CAIRN_OUT"]) / "trace"
with log.open("a", encoding="utf-8") as trace:
    for line in sys.stdin:
        req = json.loads(line)
        if req.get("cancel"):
            time.sleep(.04)
            print("cancel", file=trace)
            break
        low = req.get("effort") == "low"
        assert set(req) == {"system", "messages", "tools", "max_tokens"} | (
            {"effort", "reasoning_budget"} if low else set())
        if low:
            assert req["reasoning_budget"] == 4096
        print(line.strip(), file=trace, flush=True)
        command = req["messages"][-1]["content"]
        message = dict(role="assistant", content="ok")
        finish = "stop"
        if command in ("calls", "broken batch"):
            emit("text", text="hé")
            emit("text", text="🧪")
            message["content"] = "hé🧪!"
            message["tool_calls"] = [
                dict(type="function", id="id|" + key, function=dict(
                    name="lookup", arguments='{ "key": "' + key + '" }')) for key in ("α", "β")
            ]
            finish = "tool_calls"
            if command == "broken batch":
                message["tool_calls"][1]["function"]["arguments"] = "[1]"
        elif command == "wait":
            emit("text", text="waiting")
            continue
        elif command == "exit":
            sys.exit(7)
        elif command == "bad":
            print("invalid")
            continue
        elif command == "fail":
            emit("error", reason="synthetic failure")
            continue
        elif command == "limit":
            message["content"] = ""
            finish = "length"
        elif command == "unstreamed":
            message["content"] = "only on done"
        else:
            emit("text", text="ok")
        emit("done", message=message, finish_reason=finish,
             usage=dict(prompt_tokens=31, completion_tokens=5, cached_tokens=12,
                        **({"reasoning_tokens": 2} if low and command != "missing" else {})))
    else:
        print("eof", file=trace)

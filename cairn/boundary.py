"""Reconstruct retained desk tokens up to one offer. Never dispatch actions or score a job."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import threading

import desk_protocol as p
from pairs import save
from stalls import verified, verified_bytes
from worker import Codec, PACK, RUNTIME, guard_children, local


def require(value):
    if not value:
        raise ValueError("Cannot reconcile retained prefix with the verified recipe 1 trace")


def reconstruct(root, job, codec):
    end = json.loads((root / "end.json").read_bytes())
    cfg = json.loads(verified_bytes(root / "config.json", end["config.json"]))
    require(cfg == p.config("confirm", 660, p.SEEDS[660]))
    events = verified(root / "trace.jsonl", end["trace.jsonl"])
    pending = codec.render("system", cfg["instructions"] + cfg["private"])
    pending += codec.pad(len(pending))
    require(len(pending) == end["system"])
    live = []
    previous_offer = None
    for event in events:
        turn = event["turn"]
        if edit := event["edit"]:
            require(len(live) == edit["receipt"]["before"])
            for a, b in reversed(edit["spans"]):
                del live[a:b]
        require(len(live) == turn["reused"])
        text = event["prompt"]
        body = codec.render("user", text)
        require(len(pending)+len(body) == event["read"] == turn["read"])
        if event["job"] == job and event["offer"] and not previous_offer:
            require(event["phase"] == "primary" and not event["edit"])
            base, sep, suffix = text.rpartition("\nRelease completed work through ")
            require(sep and suffix.startswith(event["offer"]) and suffix.endswith('by adding "zap":true.'))
            plain = codec.render("user", base)
            require(len(plain) == event["base"])
            # Keep the newlines and a neutral end-of-message indication. Equal
            # length controls for position, while semantics still differ.
            neutral = base + "\nEnd of current message."
            for _ in range(len(body)-len(plain)+1):
                matched = codec.render("user", neutral)
                if len(matched) == len(body):
                    break
                neutral += " ."
            require(len(matched) == len(body))
            return live + pending, dict(original=body, omitted=plain, neutral=matched), event
        previous_offer = event["offer"]
        require(event["eos"] and turn["finish"] == "stop")
        generated = codec.tok.encode(event["raw"], parse_special=False)
        require(len(generated)+1 == turn["generated"])
        live.extend(pending + body + generated)
        pending = [codec.end, codec.newline]
        pending += codec.pad(len(live)+len(pending))
        require(len(live) == turn["live"] and len(pending) == event["pending"])
    raise ValueError("Missing offer onset")


def probe(root, job, out=None):
    codec = Codec(RUNTIME, PACK)
    prefix, variants, event = reconstruct(root, job, codec)
    plan = dict(job=job, step=event["step"], trace=json.loads((root/"end.json").read_bytes())["trace.jsonl"],
                prefix=len(prefix), cap=p.CAP, seed=42, effort="off", cold_prefill=True,
                prompts={k: dict(size=len(prefix)+len(ids), sha256=sha256(json.dumps(prefix+ids).encode()).hexdigest())
                         for k, ids in variants.items()})
    print(json.dumps(plan), flush=True)
    if out is None:
        return
    guard_children()
    out.mkdir(parents=True)
    save(out / "plan.json", plan)
    for name, ids in variants.items():
        folder = out / name
        folder.mkdir()
        def trace(kind, **fields):
            save(folder / (kind+".json"), fields)
        original = os.environ.copy()
        try:
            with local("off", folder, threading.Event(), trace) as (engine, c):
                tokens = engine.append(prefix + ids, p.CAP)
                turn, = engine.turns
                require(not engine.edits and not turn["reused"])
                raw = c.tok.decode(tokens[:-1] if tokens[-1] == c.end else tokens)
                action = p.parse(raw, turn["finish"])
                result = dict(turn=turn, action=action, reproduced=action == event["action"])
                save(folder / "result.json", result)
                print(name, action.get("tool", "answer" if "answer" in action else "invalid"),
                      "same action", result["reproduced"], flush=True)
        finally:
            os.environ.update(original)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("desk", type=Path)
    cli.add_argument("job", type=int)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--gpu-released", action="store_true")
    args = cli.parse_args()
    if bool(args.out) != args.gpu_released:
        cli.error("Use --out and --gpu-released together for three isolated next-action probes")
    probe(args.desk, args.job, args.out)

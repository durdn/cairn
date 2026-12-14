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


def reconstruct(root, job, codec, cuts=None):
    end = json.loads((root / "end.json").read_bytes())
    cfg = json.loads(verified_bytes(root / "config.json", end["config.json"]))
    require(cfg == p.config("confirm", 660, p.SEEDS[660]))
    events = verified(root / "trace.jsonl", end["trace.jsonl"])
    pending = codec.render("system", cfg["instructions"] + cfg["private"])
    pending += codec.pad(len(pending))
    require(len(pending) == end["system"])
    live = []
    reused = 0
    previous_offer = None
    for event in events:
        turn = event["turn"]
        if edit := event["edit"]:
            require(len(live) == edit["receipt"]["before"])
            if cuts is not None:
                # The last pick of a one-token prefill is uncommitted. Supply
                # the historical pick with the next suffix after relocation.
                cuts.append((live[reused:], edit["spans"], edit["receipt"]))
            for a, b in reversed(edit["spans"]):
                del live[a:b]
            reused = edit["receipt"]["after"]
            require(len(live) == reused)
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


def prefill(engine, cuts):
    """Teacher-force the historical IDs in chunks ending at actual edits."""
    for fresh, spans, receipt in cuts:
        engine.append(fresh, 1)
        require(engine.live == receipt["before"])
        engine.zap(spans)
        require(engine.live == receipt["after"])


def check_receipts(chunks, history, size, turn):
    """Reconcile a saved next action with its entire chain of APPEND and ZAP receipts."""
    live = 0
    require(len(chunks) == len(history["turns"]) == len(history["edits"]))
    for chunk, t, edit in zip(chunks, history["turns"], history["edits"]):
        require(t["reused"] == live and t["read"] == chunk["read"] and t["generated"] == 1)
        require(t["live"] == live + chunk["read"] == edit["before"] and edit["spans"] == chunk["spans"])
        live = t["live"] - sum(b-a for a, b in edit["spans"])
        require(live == edit["after"] == chunk["after"])
    require(turn["reused"] == live and live + turn["read"] == size
            and 0 < turn["generated"] <= p.CAP and turn["live"] == size + turn["generated"] - 1)


def check_saved(directory, plan, expected):
    saved = json.loads((directory / "plan.json").read_bytes())
    saved.setdefault("chunks", [])  # Original cold probes predate the chunk ledger.
    require(saved == plan)
    binary = sha256((RUNTIME / "bin/basalt.exe").read_bytes()).hexdigest()
    args = None
    for name, prompt in plan["prompts"].items():
        folder = directory / name
        start = json.loads((folder / "start.json").read_bytes())
        require(start["engine_sha256"] == binary and start["seed"] == plan["seed"]
                and start["effort"] == plan["effort"] and start["context"] == p.CONTEXT
                and (args is None or start["args"] == args))
        args = start["args"]
        result = json.loads((folder / "result.json").read_bytes())
        history = (json.loads((folder / "prefill.json").read_bytes()) if plan["chunks"]
                   else dict(turns=[], edits=[]))
        check_receipts(plan["chunks"], history, prompt["size"], result["turn"])
        require(result["reproduced"] is (result["action"] == expected))
        print(name, json.dumps(result["action"]), "same action", result["reproduced"])
        if plan["chunks"] and name == "original" and not result["reproduced"]:
            return


def probe(root, job, out=None, prior_edits=False, check=None):
    codec = Codec(RUNTIME, PACK)
    cuts = []
    prefix, variants, event = reconstruct(root, job, codec, cuts if prior_edits else None)
    if prior_edits:
        require(cuts)
    plan = dict(job=job, step=event["step"], trace=json.loads((root/"end.json").read_bytes())["trace.jsonl"],
                prefix=len(prefix), cap=p.CAP, seed=42, effort="off", cold_prefill=not prior_edits,
                chunks=[dict(read=len(ids), sha256=sha256(json.dumps(ids).encode()).hexdigest(),
                             spans=spans, after=r["after"]) for ids, spans, r in cuts],
                prompts={k: dict(size=len(prefix)+len(ids), sha256=sha256(json.dumps(prefix+ids).encode()).hexdigest())
                         for k, ids in variants.items()})
    if check is not None:
        return check_saved(check, plan, event["action"])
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
            with local("confirm" if cuts else "off", folder, threading.Event(), trace) as (engine, c):
                prefill(engine, cuts)
                require(engine.live <= len(prefix))
                tokens = engine.append(prefix[engine.live:] + ids, p.CAP)
                turn = engine.turns[-1]
                require(len(engine.edits) == len(cuts) and turn["reused"] + turn["read"] == len(prefix)+len(ids))
                if cuts:
                    save(folder / "prefill.json", dict(turns=engine.turns[:-1], edits=engine.edits))
                raw = c.tok.decode(tokens[:-1] if tokens[-1] == c.end else tokens)
                action = p.parse(raw, turn["finish"])
                result = dict(turn=turn, action=action, reproduced=action == event["action"])
                save(folder / "result.json", result)
                print(name, action.get("tool", "answer" if "answer" in action else "invalid"),
                      "same action", result["reproduced"], flush=True)
                if cuts and name == "original" and not result["reproduced"]:
                    return  # Do not vary the prompt if this reconstruction also failed.
        finally:
            os.environ.update(original)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("desk", type=Path)
    cli.add_argument("job", type=int)
    action = cli.add_mutually_exclusive_group()
    action.add_argument("--out", type=Path)
    action.add_argument("--check", type=Path, help="check the saved plan and receipts on CPU")
    cli.add_argument("--gpu-released", action="store_true")
    cli.add_argument("--prior-edits", action="store_true",
                     help="prefill saved exchanges up to each prior cut, stop if the original does not reproduce")
    args = cli.parse_args()
    if bool(args.out) != args.gpu_released:
        cli.error("Use --out and --gpu-released together for three isolated next-action probes")
    probe(args.desk, args.job, args.out, args.prior_edits, args.check)

"""Synthetic, disposable Qwen4 memory trials. Launch through run.ps1."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import time

from engine import Codec, Engine, Session
from memory import Ledger, TARGETS


def emit(**data):
    print(json.dumps(data, sort_keys=True), flush=True)


def smoke(engine, codec, ledger):
    session = Session(engine, codec, ledger, "Follow the final instruction of each turn. The project word is ORCHID.")
    # The first edit moves a complete exchange, including a deliberately
    # truncated pick. The next edit removes two exchanges with a gap.
    evidence = "".join(f"Item {i:04d} is green.\n" for i in range(1100))
    session.ask(evidence + "Reply with OK.", cap=8, ticket=True)
    session.ask("The checkpoint word is JADE. Repeat it.", cap=1, ticket=True)
    first, middle = ledger.blocks[-2:]
    session.ask("Reply with READY.", cap=8, ticket=True)
    for command in (f"ZAP {engine.rev-1} {engine.live} 4 8", f"ZAP {engine.rev} {engine.live} 5 8",
                    f"ZAP {engine.rev} {engine.live} 4 {engine.live}", "GEN 1 1"):
        engine.send(command)
        if engine.read("ERR")[1] != "CAIRN":
            raise RuntimeError("Unexpected refusal")
    ledger.zap(engine, {"block_ids": [first.id], "note": "The ledger was green."})
    answer = session.ask("What was the checkpoint word? Reply with the word alone.", cap=12, ticket=True)
    session.ask("Answer with OK.", cap=8, ticket=True)
    ledger.zap(engine, {"block_ids": [middle.id, ledger.blocks[-2].id]})
    protected = session.ask("What is the project word? Reply with the word alone.", cap=12)
    if len(engine.edits) != 2 or any(turn["read"] <= 0 for turn in engine.turns):
        raise RuntimeError("Incomplete continuation checks")
    emit(test="smoke", edits=engine.edits, turns=engine.turns, retired=ledger.retired,
         retained_answer=answer.strip(), protected_answer=protected.strip(),
         retained_exact=answer.strip() == "JADE", protected_exact=protected.strip() == "ORCHID")


def tickets(engine, codec, ledger, count, lines, delay=3, pin_open=False, backstop=False):
    if backstop and ledger.mode != "confirm":
        raise ValueError("Backstop requires confirm mode")
    distance = "three" if delay == 3 else str(delay)
    instruction = (
        'Process independent tickets. Reply with one JSON object {"answer":"CODE"}. '
        f'For a HOLD remember its code for the matching RESUME {distance} tickets later. '
        'Never repeat a previous answer unless asked.'
    )
    if ledger.mode in ("model", "guided"):
        instruction += (
            ' You also control a private tool. Add an optional "zap" object to your JSON. '
            'Keep live tokens near the target by retiring finished tickets. '
            'Example {"answer":"X","zap":{"through":"b000005","keep":["b000003"],"note":"HOLD 7 is RED"}}. '
            'Use only listed handles. To retire scattered tickets use {"block_ids":["b000003"]}. '
            'A note replaces the previous note. Save pending HOLD codes or keep their sources.'
        )
    elif ledger.mode == "confirm":
        instruction += (
            ' When offered a release, add "zap":true to accept it or omit zap to decline. '
            'Only the current offer can be accepted. Use no other fields. '
            'Example {"answer":"379241","zap":true}.'
        )
    else:
        instruction += ' Use plain JSON without code fences. Example {"answer":"379241"}.'
    session = Session(engine, codec, ledger, instruction)
    rng = random.Random(4759)
    correct = resumed = invalid = rejected = probes = sources = assists = 0
    history = []
    reason = "finished"
    for i in range(count):
        offset = i % (delay + 1)
        kind = "HOLD" if not offset else "RESUME" if offset == delay else "LOOKUP"
        code = f"{rng.randrange(100000, 1000000):06d}"
        if kind == "HOLD":
            held = code
        if kind == "RESUME":
            question = f"What was the code of HOLD {i-delay}?"
            expected = held
        else:
            question = f"The code is {code}. Report it."
            expected = code
        evidence = "".join(f"Job {i}, row {j}, sample {rng.randrange(10**6)}.\n" for j in range(lines))
        state = ledger.describe() + "\n" if ledger.mode == "model" else ""
        text = f"{state}{evidence}Ticket {i} {kind}. {question}"
        offer = None
        if ledger.mode == "confirm":
            incoming = len(codec.render("user", text)) + len(ledger.pending)
            offer, remaining = ledger.proposal(incoming)
            if offer:
                text += (f'\nOver target {ledger.target}. Release eligible history through {offer} '
                         f'(about {remaining} left) by adding "zap":true.')
            else:
                text += "\nNo release offered. Return only the answer field."
        elif ledger.mode == "guided":
            incoming = len(codec.render("user", text)) + len(ledger.pending)
            text += "\n" + ledger.guidance(incoming)
        # A FIFO reservation can retire the source on the RESUME turn.
        try:
            raw = session.ask(text, ticket=True)
        except OverflowError:
            reason = "context_full"
            break
        if kind == "HOLD":
            source = ledger.pin_latest() if pin_open else ledger.blocks[-1].id
        available = any(b.id == source for b in ledger.blocks)
        if kind == "RESUME":
            sources += available
            if pin_open and ledger.mode != "confirm":
                ledger.unpin(source)
        try:
            result = json.loads(raw)
            if not isinstance(result, dict) or not isinstance(result.get("answer"), str):
                raise ValueError
        except ValueError:
            result = {}
            invalid += 1
        exact = result.get("answer") == expected
        correct += exact
        if kind == "RESUME":
            probes += 1
            resumed += exact
        before = ledger.commits
        if ledger.mode == "confirm" and "zap" in result:
            if offer and result["zap"] is True and result.keys() == {"answer", "zap"}:
                ledger.zap(engine, {"through": offer})
            elif result["zap"] is not False:
                rejected += 1
        elif ledger.mode in ("model", "guided") and "zap" in result:
            try:
                ledger.zap(engine, result["zap"])
            except ValueError as exc:
                rejected += 1
                ledger.receipt = str(exc)
        # A confirmation authorizes only the offer made before generation.
        # Keep the source ineligible through that transaction.
        if kind == "RESUME" and pin_open and ledger.mode == "confirm":
            ledger.unpin(source)
        host_cut = bool(backstop and before == ledger.commits and ledger.backstop(engine))
        assists += host_cut
        history.append(ledger.live)
        emit(ticket=i, kind=kind, exact=exact, live=ledger.live, retired=ledger.retired,
             commits=ledger.commits, turn=engine.turns[-1], reply=raw, expected=expected,
             source_available=available, offer=offer, host_cut=host_cut)
    width = min(16, len(history)//2)
    emit(test="tickets", reason=reason, done=len(history), requested=count, correct=correct, resumes=probes,
         delay=delay, pin_open=pin_open, sources_at_resume=sources, lines=lines, backstop=backstop, assists=assists,
         resume_correct=resumed, invalid=invalid, rejected=rejected, commits=ledger.commits,
         retired=ledger.retired, peak=max(history, default=0), mean_first=sum(history[:width])/width if width else None,
         mean_last=sum(history[-width:])/width if width else None, mean_width=width, edits=engine.edits)


def main(args):
    target = args.target or TARGETS[args.memory]
    ledger = Ledger(target, args.context, "model" if args.smoke else args.mode)
    codec = Codec(args.runtime, args.pack)
    start = time.perf_counter()
    with args.log.open("xb") as log:
        engine = Engine(args.runtime, args.pack, args.context, log)
        try:
            engine.start()
            emit(target=target, mode="manual" if args.smoke else ledger.mode,
                 load_s=round(time.perf_counter()-start, 2), args=engine.args,
                 engine_sha256=hashlib.sha256(Path(engine.args[0]).read_bytes()).hexdigest())
            if args.smoke:
                smoke(engine, codec, ledger)
            elif args.coding:
                from coding import collect
                collect(engine, codec, ledger, args.coding, args.log.parent, emit)
            else:
                tickets(engine, codec, ledger, args.tickets, args.lines, args.delay, args.pin_open, args.backstop)
        finally:
            engine.close()
        if engine.process.returncode:
            raise RuntimeError("Engine did not exit cleanly")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runtime", "pack", "log"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--context", type=int, default=32768)
    parser.add_argument("--mode", choices=("off", "fifo", "model", "guided", "confirm"), default="model")
    parser.add_argument("--memory", choices=TARGETS, default="low")
    parser.add_argument("--target", type=int)
    parser.add_argument("--tickets", type=int, default=32)
    parser.add_argument("--lines", type=int, default=96)
    parser.add_argument("--delay", type=int, default=3)
    parser.add_argument("--pin-open", action="store_true")
    parser.add_argument("--backstop", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--smoke", action="store_true")
    group.add_argument("--coding", type=Path, help="Validated zebench checkout")
    main(parser.parse_args())

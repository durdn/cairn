"""Synthetic reviewer trials under the existing exclusive worker lease."""
from contextlib import contextmanager
import hashlib
import json
import socket
import subprocess
import threading
import time

import psutil

from engine import Engine, NO_WINDOW
from review_bench import CAP, SYSTEM, prompt, selection
import worker


class Fresh(Engine):
    """Ordinary GEN resets state on a cache miss. Reject any prefix hit."""
    def start(self):
        if int(self.read("READY")[1]) < self.context:
            raise RuntimeError("Engine offered a smaller context")

    def generate(self, ids):
        if not ids or len(ids) + CAP > self.context:
            raise ValueError("Invalid input length")
        self.send(f"GEN {CAP} seed=42 " + ",".join(map(str, ids)))
        out = []
        while (part := self.read("T", "DONE"))[0] == "T":
            out.append(int(part[1]))
        if (not 0 < len(out) <= CAP or int(part[1]) != len(out) or int(part[2]) != len(ids)
                or int(part[8]) or int(part[14]) != len(ids) or int(part[7]) or part[5] == "cancel"):
            raise RuntimeError("Unverified fresh prompt")
        self.turns.append(dict(reused=0, read=len(ids), generated=len(out), live=len(ids)+len(out)-1,
                               prompt_ms=float(part[3]), decode_ms=float(part[4]), finish=part[5]))
        return out


class Rebuild(Fresh):
    # Consecutive post-cut prompts can share a complete preceding prefix.
    prompt_cache = 0


@contextmanager
def meter(report):
    """Sample whole card occupancy, including desktop and display allocations."""
    proc = subprocess.Popen(["nvidia-smi", "--query-gpu=memory.used,power.draw",
                             "--format=csv,noheader,nounits", "--loop-ms=250"],
                            stdout=subprocess.PIPE, text=True, creationflags=NO_WINDOW)
    samples = []

    def sample():
        for line in proc.stdout:
            used, watts = line.strip().split(",")
            samples.append((int(used), float(watts)))

    reader = threading.Thread(target=sample, daemon=True)
    reader.start()
    try:
        yield samples
    finally:
        if proc.poll() is None:
            proc.terminate()
        proc.wait(timeout=10)
        reader.join(timeout=3)
        proc.stdout.close()
        if samples:
            report.update(card_before_mib=samples[0][0], card_peak_mib=max(m for m, _ in samples),
                          peak_w=max(w for _, w in samples), samples=len(samples))


@contextmanager
def gpu(args, out, report):
    report["target"] = args.target
    cancel = threading.Event()
    timer = threading.Timer(args.seconds, cancel.set)
    timer.start()
    try:
        with meter(report) as samples:
            def trace(event, **data):
                if event == "start":
                    report["engine_sha256"] = data["engine_sha256"]

            cls = {"cairn": Engine, "rebuild": Rebuild}.get(args.arm, Fresh)
            with worker.local("off", out, cancel, trace, parity=True, engine_class=cls) as (engine, codec):
                system = codec.render("system", SYSTEM)
                system += codec.pad(len(system))
                if args.arm == "fresh":
                    def choose(packet):
                        ids = system + codec.render("user", prompt(packet)) + codec.tok.encode('{"choice":"')
                        answer = engine.generate(ids)
                        text = codec.tok.decode(answer[:-1] if answer[-1] == codec.end else answer)
                        ref, extra = selection(text, packet)
                        return ref, dict(engine.turns[-1], choice_id=answer[0], **extra)
                else:
                    choose = continuation(args, out, engine, codec, system)
                if samples:
                    report["card_ready_mib"] = samples[-1][0]
                yield choose, psutil.Process(engine.process.pid)
    finally:
        timer.cancel()
    with socket.socket() as test:
        test.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        test.bind(("127.0.0.1", 8791))
        report["released"] = True


def continuation(args, out, engine, codec, system):
    """Keep exact token groups for checking a cut independently of the cache."""
    from memory import Ledger
    ledger = Ledger(args.target, engine.context, "fifo")
    groups = {}
    snapshots = {}
    if args.arm == "rebuild":
        if not args.source:
            raise ValueError("specify the synthetic Cairn run")
        snapshots = json.loads((args.source / "survivors.json").read_text())
        if snapshots["week"] != args.week or snapshots["target"] != args.target:
            raise ValueError("wrong survivor set")

    def digest(tokens):
        return hashlib.sha256(json.dumps(tokens).encode()).hexdigest()

    def choose(packet):
        at = str(packet["decision"]["ref"])
        body = codec.render("user", prompt(packet)) + codec.tok.encode('{"choice":"')
        stats = {}
        if args.arm == "cairn":
            active = {n["refs"][0] for n in packet["notes"]}
            for key in list(ledger.pinned):
                if not active.intersection(groups[key][0]):
                    ledger.unpin(key)
            first = not ledger.blocks
            incoming = (system if first else ledger.pending) + body
            retired, commits = ledger.retired, ledger.commits
            ledger.reserve(engine, len(incoming), CAP)
            prefix = system + [t for b in ledger.blocks[1:] for t in groups[b.id][1]]
            if not first and len(prefix) != engine.live + len(ledger.pending):
                raise RuntimeError("surviving token count diverged")
            stats.update(cuts=ledger.commits-commits, retired=ledger.retired-retired,
                         pinned=sorted(ledger.pinned), kept=[b.id for b in ledger.blocks])
            if ledger.commits:
                snapshots[at] = prefix
                stats.update(input_sha256=digest(prefix + body))
            if stats["cuts"]:
                stats.update(edit_ms=engine.edits[-1]["ms"])
            answer = engine.append(incoming, CAP)
            if first:
                ledger.record(len(system), [])
            tail = [answer[-1]]
            if answer[-1] != codec.end:
                tail.extend(codec.tok.encode('"}') + [codec.end])
            tail.append(codec.newline)
            group = body + answer[:-1] + tail
            padding = codec.pad(len(group))
            ledger.record(len(group) + len(padding), tail + padding, protected=False)
            prior = {ref for key in ledger.pinned for ref in groups[key][0]}
            new = active - prior
            handle = ledger.blocks[-1].id
            groups[handle] = (new, group + padding)
            if new:
                ledger.pin_latest()
            if ledger.live != engine.live:
                raise RuntimeError("ledger diverged")
            stats.update(over_target=ledger.live > args.target)
            if ledger.commits:
                (out / "survivors.json").write_text(json.dumps(dict(snapshots, week=args.week, target=args.target)))
        elif args.arm == "rebuild":
            # Other checkpoints use fresh retrieval and are excluded from cut comparisons.
            prefix = snapshots.get(at, system)
            stats.update(rebuilt=at in snapshots)
            if at in snapshots:
                stats.update(input_sha256=digest(prefix + body))
            answer = engine.generate(prefix + body)
        else:
            recent = dict(packet, notes=[n for n in packet["notes"] if n["refs"][-1] > int(at)-100])
            ids = system + codec.render("user", prompt(recent)) + codec.tok.encode('{"choice":"')
            answer = engine.generate(ids)
            packet = recent
        ref, extra = selection(codec.tok.decode(answer), packet)
        return ref, dict(engine.turns[-1], **stats, **extra)

    return choose

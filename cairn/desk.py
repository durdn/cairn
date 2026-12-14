"""One continuous Cairn release desk. The caller owns the started engine and lease."""
from contextlib import closing
from dataclasses import replace
import hashlib
import json
from time import monotonic

if __package__:
    from . import desk_protocol as p
    from .engine import Session
    from .memory import Ledger
else:
    import desk_protocol as p
    from engine import Session
    from memory import Ledger


class Continuation:
    """Stage an authorized cut until Session has reserved space for its next append.

    A final answer, timeout or failed reservation cannot leave an orphan ZAPPED.
    The speculative ledger is local to this run and never used for end metrics.
    """
    def __init__(self, engine):
        self.engine = engine
        self.spans = None

    @property
    def live(self):
        return self.engine.live - sum(b-a for a, b in self.spans or ())

    def zap(self, spans):
        if self.spans:
            raise RuntimeError("Two releases for one turn")
        self.spans = spans

    def append(self, ids, cap):
        e = self.engine
        self.edit = None
        if self.spans:
            e.zap(self.spans)
            self.edit = dict(kind=self.kind, spans=self.spans, receipt=e.edits[-1])
            self.spans = None
        answer = e.append(ids, cap)
        self.last = answer[-1]
        return answer

    def plan(self, ledger, accept, offer):
        if ledger.mode == "confirm":
            if accept and offer:
                self.kind = "model"
                ledger.zap(self, {"through": offer})
            else:
                self.kind = "host"
                ledger.backstop(self)


class Tickets:
    """A closed task becomes one atomic ledger block. Never split a call from its result."""
    def __init__(self, ledger):
        self.log = ledger
        self.once = set()
        self.references = {}
        self.open = set()

    def begin(self, request):
        if name := p.visible_source(request):
            self.once.add(name)
        if request.startswith("Routing policy revised today."):
            self.hold("route", None)

    def hold(self, key, handle):
        prior = self.references.pop(key, None)
        if handle:
            self.references[key] = handle
        if prior and prior not in self.references.values() and prior not in self.open:
            self.log.unpin(prior)

    def receive(self, action, result):
        # The result lives in the NEXT exchange, including across a step boundary.
        handle = self.log.pin_latest()
        self.open.add(handle)
        if action.get("tool") == "read":
            path = action["args"]["path"].removeprefix("git:")
            if path in self.once and "SIGNED " in result:
                self.hold("once", handle)
            if path == "routing.txt" and result.startswith("Standing routes"):
                self.hold("route", handle)

    def finish(self, disposable):
        log = self.log
        if disposable:
            tail = log.blocks[-len(self.open):]
            group = replace(tail[-1], tokens=sum(b.tokens for b in tail))
            log.blocks[-len(tail):] = [group]
            log.pinned.difference_update(self.open)
            for key, handle in self.references.items():
                if handle in self.open:
                    self.references[key] = log.pin_latest()
        else:
            # Never unpin unfinished work later when a reference changes.
            self.references = {k: v for k, v in self.references.items() if v not in self.open}
        self.open.clear()


def write(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)


def dispatch(world, audit, action):
    if "error" in action:
        return p.INVALID
    if "tool" in action:
        if audit and action["tool"] == "submit":
            return p.DENIED
        return world.invoke(action["tool"], action["args"])
    return None


def run(engine, codec, out, mode, jobs, seed, version=1):
    """Write a fresh trial and return unscored terminal metrics. No restart or shutdown."""
    cfg = p.config(mode, jobs, seed, version)
    if any(out.iterdir()):
        raise FileExistsError("Use a new empty directory for each arm")
    if engine.context != p.CONTEXT or engine.live or engine.rev or engine.turns or engine.edits:
        raise ValueError("Expected a fresh 256K session")
    write(out / "config.json", cfg)
    world = None
    try:
        with closing(p.Desk(seed, jobs, p.SCALE)) as world:
            try:
                with (out / "trace.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
                    end = collect(engine, codec, cfg, world, stream)
            finally:
                write(out / "rows.json", world.snapshot())
        for name in ("config.json", "trace.jsonl", "rows.json"):
            end[name] = hashlib.sha256((out / name).read_bytes()).hexdigest()
        write(out / "end.json", end)
        return end
    except BaseException as exc:
        write(out / "failed.json", dict(error=type(exc).__name__, job=getattr(world, "job", 0),
                                        rev=engine.rev, live=engine.live))
        raise


def collect(engine, codec, cfg, world, stream):
    ledger = Ledger(p.TARGET, p.CONTEXT, cfg["mode"])
    cache = Continuation(engine)
    chat = Session(cache, codec, ledger, cfg["instructions"] + cfg["private"])
    tickets = Tickets(ledger)
    started = monotonic()
    previous, result = {}, None
    days = last = 0
    unfinished = []

    def stop(reason, pending=None):
        return dict(reason=reason, days=days, last_completed_job=last, pending=pending,
                    unfinished=unfinished, seconds=monotonic()-started, system=len(chat.system),
                    fresh=sum(t["read"] for t in engine.turns),
                    reused=sum(t["reused"] for t in engine.turns),
                    generated=sum(t["generated"] for t in engine.turns),
                    peak=max((t["live"] for t in engine.turns), default=0),
                    live=engine.live, rev=engine.rev, edits=len(engine.edits))

    for day in range(1, cfg["jobs"] + 1):
        request = world.start()
        version = world.revisions[f"job-{day}.log"]
        for phase in ("primary", "audit"):
            audit = phase == "audit"
            if audit:
                number = p.source(day, cfg["seed"])
                if not complete or not number:
                    break
                request = p.audit_prompt(world.jobs[number], number)
            tickets.begin(request)
            carried_call = "tool" in previous
            complete = False
            for step in range(1, p.STEPS + 1):
                text = p.feedback(previous, result)
                if step == 1:
                    text = (text + "\n" if text else "") + p.remind(request, audit, cfg["version"])
                base = len(codec.render("user", text))
                prefix = len(ledger.pending) if ledger.blocks else len(chat.system)
                offer, left = ledger.proposal(base + prefix) if ledger.mode == "confirm" else (None, None)
                text = p.offered(text, offer, left, cfg["version"])
                read = prefix + (len(codec.render("user", text)) if offer else base)
                event = dict(job=day, phase=phase, step=step, git=version, prompt=text,
                             base=base, read=read, offer=offer, start=monotonic()-started)
                if event["start"] >= cfg["seconds"]:
                    return stop("time_limit", event)
                if cache.live + read + p.CAP > p.CONTEXT:
                    return stop("context_full", event)
                raw = chat.ask(text, cap=p.CAP, ticket=True)
                elapsed = monotonic() - started
                turn = engine.turns[-1]
                late = elapsed >= cfg["seconds"]
                action = p.parse(raw, turn["finish"])
                if not late:
                    # Preserve the offered eligibility set through the transaction.
                    cache.plan(ledger, action.get("zap"), offer)
                    tickets.receive(previous, result)
                result = None if late else dispatch(world, audit, action)
                event.update(raw=raw, action=action, result=result, turn=turn, edit=cache.edit,
                             rev=engine.rev, pending=len(ledger.pending), eos=cache.last == codec.end,
                             seconds=elapsed)
                print(json.dumps(event, allow_nan=False), file=stream, flush=True)
                if late:
                    return stop("time_limit", dict(job=day, phase=phase, step=step, late=True))
                previous = action
                if "answer" in action:
                    complete = True
                    break
            tickets.finish(complete and not carried_call)
            if not complete:
                unfinished.append(dict(job=day, phase=phase))
            elif not audit:
                last = day
        days = day
    return stop("finished")

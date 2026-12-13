"""Reproducible teacher actions through the real parser, with KV deletion boundaries."""

from pathlib import Path
from random import Random
import json
from zap.chat import Chat, MODEL, TEXT, END, EOS, CALL
from zap.session import Session, Segment
from zap.study.recovery.lessons import World, case, turn, NOTE_KINDS, KINDS
from zap.study.field.office import Office, REGIONS
from .desk import DESK, ticket_mode

HERE = Path(__file__).parent
OUT = HERE.parent / "results/endurance"
AUDIT = "target length: low\nAudit records. Never submit anything. Answer with the requested code or UNKNOWN. Keep all signed codes from a one-time report for handover. Follow the catalog for archived work."


class Tape:
    def __init__(self):
        self.events = []

    def empty(self):
        return {}

    def prefill(self, state, tokens, cancelled):
        self.events.append(dict(tokens=tokens))
        return state

    def compact(self, state, deletion):
        self.events.append(dict(delete=deletion))
        return state, {}


class Author:
    def __init__(self, tok, desk=False, tools=None):
        self.tools = tools
        self.tape = Tape()
        self.a = Chat(Session(self.tape, None, limit=180224), tok, autonomous=True)
        if desk:
            ticket_mode(self.a)
        self.items = []
        self.domain = "task"

    def request(self, system, prompt, domain):
        self.domain = domain
        self.items = (
            [dict(role="system", content=system)] if self.a.tools is None else []
        ) + [dict(role="user", content=prompt)]

    def act(self, world, name, args, teach=True):
        a = self.a
        s = a.session
        if self.tools is not None and self.items:
            parts = a._inputs(self.items, self.tools, "none")
            parts.append(a._manifest(parts))
            a.tools, a.effort, a.awaiting = self.tools, "none", {}
        else:
            parts = turn(a, self.items) if self.items else []
        off = sum(len(p.tokens) for p in parts)
        pressure = (len(s.tokens) + off) / a.memory.target
        content = (
            TEXT + args
            if name == "answer"
            else name
            + CALL
            + json.dumps(dict(name=name, args=args), separators=(",", ":"))
        )
        ids = a.encode(MODEL + content + END + EOS)
        parts += a._split(ids)
        s.append(s.epoch, parts)
        if teach:
            self.tape.events[-1].update(
                off=off,
                length=len(ids) - 1,
                kind=name,
                domain=self.domain,
                pressure=pressure,
            )
        calls, ans, _ = a.parsed
        self.items = []
        if name == "answer":
            assert not calls and ans == args
            return
        (call,) = calls
        assert call["function"] == dict(name=name, arguments=args)
        if name == "zap":
            r = a._model_zap(call, calls, {"zap"})
            body = f"[{s.next_id()} tool_result zap]\n" + json.dumps(
                r, separators=(",", ":")
            )
            ids = a._framed(dict(role="tool", name="zap", content=body))
            s.append(s.epoch, [Segment(ids, "tool_result", False, "zap", call["id"])])
            return
        a.awaiting = {call["id"]: name}
        a.memory.remember_call(call)
        r = world.invoke(name, args)
        self.items = [dict(role="tool", tool_call_id=call["id"], content=r)]
        return r

    def done(self):
        self.a.session.close()
        return self.tape.events


def file_note(job, report):
    return f"Job {job} " + ", ".join(
        line[7:] for line in report.splitlines() if line.startswith("SIGNED ")
    )


def calendar(tok, seed, days, scale):
    rng = Random(seed)
    t = Author(tok, True)
    o = Office(seed, days, scale)
    policy = DESK
    t.a.session.issued_blocks = rng.choice([0, 0, 240, 1836, 9876, 65314])
    last = None
    try:
        for i in range(1, days + 1):
            prompt = o.start()
            t.request(policy, prompt, "desk")
            if len(t.a.session.tokens) > rng.randrange(6800, 8800):
                t.act(o, "zap", dict(through="previous"))
            code, lane, receipt = o.expected
            if i > 1 and rng.random() < 0.15:
                bad = dict(code="A0000", lane="rose")
                for _ in range(rng.randint(1, 2)):
                    t.act(o, "submit", bad, False)
            report = t.act(o, "read", dict(path=o.file))
            if o.one_time:
                t.act(o, "zap", dict(note=file_note(i, report)))
                last = i
            t.act(o, "read", dict(path="routing.txt"))
            t.act(o, "submit", dict(code=code, lane=lane))
            if o.timeout:
                t.act(o, "status", dict(job=str(i)))
            t.act(o, "answer", receipt)
            assert o.score(receipt)["exact"]
            if i >= 3 and rng.random() < 0.35:
                j = rng.choice([last, 1])
                region = rng.choice(REGIONS)
                t.request(
                    policy,
                    f"Read-only audit job {j}. Give only the signed {region} code. No submissions.",
                    "audit",
                )
                if j != last:
                    t.act(o, "read", dict(path=f"git:job-{j}.log"))
                t.act(o, "answer", o.jobs[j]["codes"][region])
    finally:
        o.close()
    return t.done()


def short(tok, kind, seed, mode):
    c = case(kind, seed, False)
    t = Author(tok)
    if mode % 2:
        from zap.study.field.office import SYSTEM

        c["system"] = c["system"].replace(SYSTEM, AUDIT)
    w = World(c)
    t.a.memory.note = c["prior"]
    t.request(c["system"], c["prompt"], kind)
    for name, args in c["setup"]:
        t.act(w, name, args, False)
    for name, args in c["actions"]:
        if name == "zap":
            prefix = "Route East to gold. " if kind == "carry" else ""
            args = dict(
                note=prefix
                + file_note(c["prompt"].split()[1].strip("."), w.events[-1]["result"])
            )
        t.act(w, name, args)
    if kind in NOTE_KINDS:
        assert c["later"] in t.a.memory.note
        t.request(c["system"], c["question"], "recall")
        t.act(w, "answer", c["later"])
    return t.done()


def samples(tok, shard, seed):
    for i in range(2):
        yield calendar(tok, seed + shard * 64 + i, 8 + (i * 3), 2 + i)
    for i in range(2):
        for j, k in enumerate(KINDS):
            yield short(tok, k, seed + shard * 64 + 4 + 8 * i + j, i)

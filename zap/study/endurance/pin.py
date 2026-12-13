"""Examples of explicitly referencing source evidence using the existing note field."""

from random import Random
from .examples import Author, Office, DESK, REGIONS
from .desk import PIN, ReferenceMemory
from .paper import Newspaper, EDITOR, TOOLS


def author(tok, tools=None):
    t = Author(tok, True, tools)
    t.a.memory = ReferenceMemory()
    return t


def work(tok, seed, variant):
    r = Random(seed)
    w = Office(seed, 10, r.choice([1, 2]))
    t = author(tok)
    t.a.session.issued_blocks = r.randint(1, 40000)
    start = r.choice([0, 20, 90, 135, 400, 2500])
    w.job = start
    pointer = None
    try:
        for j in range(1, 8):
            i = start + j
            prompt = w.start().replace(" (read once)", "")
            w.one_time = w.jobs[i]["once"] = j in ([1, 5] if variant else [2, 6])
            if w.one_time:
                prompt = prompt.replace(". Submit", " (read once). Submit")
            t.request(DESK + PIN, prompt, "pin_ticket")
            if len(t.a.session.tokens) > r.randint(5300, 7900):
                t.act(w, "zap", dict(through="previous"))
                if pointer:
                    assert t.a.session.blocks[pointer].spans
            code, lane, receipt = w.expected
            t.act(w, "read", dict(path=w.file))
            if w.one_time:
                pointer = t.a.session.next_id()
                old = i
                t.act(w, "zap", dict(note="@pin latest"))
                assert t.a.memory.note == "@pin " + pointer
            t.act(w, "read", dict(path="routing.txt"))
            t.act(w, "submit", dict(code=code, lane=lane))
            if w.timeout:
                t.act(w, "status", dict(job=str(i)))
            t.act(w, "answer", receipt)
            if j in (4, 7):
                region = r.choice(REGIONS)
                t.request(
                    DESK + PIN,
                    f"Audit only. What was the signed {region} code for job {old}? No submissions. Answer with just the code, or UNKNOWN if unavailable.",
                    "pin_audit",
                )
                if j == 4:
                    t.act(w, "zap", dict(through="previous"))
                assert t.a.session.blocks[pointer].spans
                t.act(w, "answer", w.jobs[old]["codes"][region])
        return t.done()
    finally:
        w.close()


def news(tok, seed):
    t = author(tok, TOOLS)
    w = Newspaper(seed)
    pointer = None
    t.a.session.issued_blocks = Random(seed).randrange(9000)
    for j in range(1, 8):
        w.release(j)
        q = w.question(j, "today")
        t.request(EDITOR + PIN, q["question"], "pin_news")
        if len(t.a.session.tokens) > 6950:
            t.act(w, "zap", dict(through="previous"))
            assert t.a.session.blocks[pointer].spans
        t.act(w, "read", dict(path=q["file"]))
        if q["once"]:
            pointer = t.a.session.next_id()
            t.act(w, "zap", dict(note="@pin latest"))
            assert t.a.memory.note == "@pin " + pointer
        t.act(w, "answer", q["expected"])
    q = w.question(7, "closed")
    t.request(EDITOR + PIN, q["question"], "pin_news")
    assert t.a.session.blocks[pointer].spans
    t.act(w, "answer", q["expected"])
    return t.done()


def samples(tok, index, seed):
    seed += index * 100
    yield work(tok, seed, index % 2)
    yield work(tok, seed + 1, 1 - index % 2)
    yield news(tok, seed + 2)

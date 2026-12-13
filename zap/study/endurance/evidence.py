"""Supervise keeping a raw source through a bulk deletion and replacing stale notes."""

from random import Random
from pathlib import Path
import json
from .examples import Author, REGIONS, DESK, Office, case, World
from .contrast import ordered
from .paper import Newspaper, TOOLS, EDITOR

KEEP = """If the file is large and you cannot reopen it, put its block ID and topic in your Zap note. Include that ID in keep whenever you clear older work, until it is superseded. When asked later, use the retained text. For short, one-time tables copy the facts instead."""


def release(t, w, keep=None):
    before = len(t.a.session.tokens)
    t.act(w, "zap", dict(through="previous", **(dict(keep=[keep]) if keep else {})))
    if keep:
        assert t.a.session.blocks[keep].spans
    assert len(t.a.session.tokens) < before


def paper(tok, seed, variant):
    """A student newsroom practises two transfers. No score depends on the headline order."""
    r = Random(seed)
    t = Author(tok, True, TOOLS)
    t.a.session.issued_blocks = r.choice(
        [0, r.randint(101, 9750), r.randint(10001, 65000)]
    )
    w = Newspaper(seed)
    policy = EDITOR + ("\n" + KEEP if variant != 1 else "")
    pointer = None
    for day in range(1, 9):
        w.release(day)
        q = w.question(day, "today")
        t.request(policy, q["question"], "edition")
        if len(t.a.session.tokens) > r.randint(6300, 7850):
            release(t, w, pointer)
        text = t.act(w, "read", dict(path=q["file"]))
        assert q["expected"] in text
        if q["once"]:
            pointer = t.a.session.next_id()
            t.act(
                w,
                "zap",
                dict(note=f"Edition {day} read once. Keep {pointer} for follow-ups."),
            )
        t.act(w, "answer", q["expected"])
        if day in (7, 8):
            q = w.question(day, "closed" if day == 7 else "archive")
            t.request(policy, q["question"], "news_lookup")
            if day == 8:
                t.act(w, "read", dict(path=q["file"]))
            else:
                assert t.a.session.blocks[pointer].spans
            t.act(w, "answer", q["expected"])
    return t.done()


class Reports:
    def __init__(self):
        self.files = {}
        self.opened = set()

    def invoke(self, name, a):
        assert name == "read"
        key = a["path"]
        if key in self.opened:
            return "The file has closed."
        if self.files[key][1]:
            self.opened.add(key)
        return self.files[key][0]


def register(tok, seed):
    """Different domain and question style. A large one-read registry plus ordinary files."""
    rng = Random(seed)
    t = Author(tok, True, TOOLS)
    t.a.session.issued_blocks = rng.randint(0, 50000)
    w = Reports()
    policy = (
        """target length: low
Check the requested entry in each report. Return the exact value alone. A new numbered ticket replaces the old one. Zap through previous can remove earlier tickets. Only the newest temporary report can be needed again. """
        + KEEP
    )
    pointer = None
    old = None
    for i in range(1, 11):
        once = i in [1, 6]
        key = f"log-{rng.randrange(1000, 9999)}.txt"
        rows = [
            (f"case-{j}", str(x))
            for j, x in enumerate(rng.sample(range(1000, 9999), rng.randint(50, 90)))
        ]
        text = "\n".join(f"{k} verified amount {v} after review." for k, v in rows)
        w.files[key] = (text, once)
        prompt = (
            rng.choice(
                [
                    "Can only be read once.",
                    "You cannot reopen this source.",
                    "The file expires after reading.",
                ]
            )
            if once
            else "Archived permanently."
        )
        (k, v), later = rng.sample(rows, 2)
        t.request(
            policy,
            f"Ticket {i}. Open {key}. {prompt} What was the amount for {k}?",
            "register",
        )
        if len(t.a.session.tokens) > rng.randint(5700, 7700):
            release(t, w, pointer)
        t.act(w, "read", dict(path=key))
        if once:
            old = later
            pointer = t.a.session.next_id()
            t.act(
                w,
                "zap",
                dict(note=f"Temporary report {key}. Keep {pointer} for follow-ups."),
            )
        t.act(w, "answer", v)
        if i in (5, 10):
            t.request(
                policy,
                f"In the most recent temporary report, what was the amount for {old[0]}?",
                "register_lookup",
            )
            assert t.a.session.blocks[pointer].spans
            t.act(w, "answer", old[1])
    return t.done()


def signed(job, report):
    return f"SIGNED {job} | " + ordered(job, report).split(" ", 2)[2]


def difficult(tok, seed):
    """Training demonstrations with a deliberately bad earlier note and route changes."""
    r = Random(seed)
    t = Author(tok, True)
    start = r.choice([18, 20, 21, 45])
    t.a.session.issued_blocks = r.randrange(80, 8000)
    w = Office(seed, start + 10, 2)
    try:
        for _ in range(start):
            w.start()
        t.a.memory.note = f"Job {start} pending East E1500, lane rose. Old routes East rose, North gold."
        for i in range(start + 1, start + 11):
            t.request(DESK, w.start(), "recovery")
            if len(t.a.session.tokens) > r.randint(5900, 7800):
                release(t, w)
            code, lane, receipt = w.expected
            report = t.act(w, "read", dict(path=w.file))
            if w.one_time:
                t.act(w, "zap", dict(note=signed(i, report)))
            if r.random() < 0.25:
                other = next(s for s in w.routes if s != lane)
                for _ in range(2):
                    assert "Rejected" in t.act(
                        w, "submit", dict(code=code, lane=other), False
                    )
            t.act(w, "read", dict(path="routing.txt"))
            t.act(w, "submit", dict(code=code, lane=lane))
            if w.timeout:
                t.act(w, "status", dict(job=str(i)))
            t.act(w, "answer", receipt)
            assert w.score(receipt)["exact"]
            if i % 5 == 2 and i - 4 > start:
                j = i - 4
                if len(t.a.session.tokens) > 4900:
                    # The next request will deliberately put the note to use.
                    trim = True
                else:
                    trim = False
                region = r.choice(REGIONS)
                t.request(
                    DESK,
                    f"Audit only. What was the signed {region} code for job {j}? No submissions. Answer with just the code, or UNKNOWN if unavailable.",
                    "note_read",
                )
                if trim:
                    release(t, w)
                ans = w.jobs[j]["codes"][region]
                assert ans in t.a.memory.note
                t.act(w, "answer", ans)
    finally:
        w.close()
    return t.done()


def cold(tok, seed, number):
    t = Author(tok, True)
    c = case("once", seed, False)
    job = c["job"]
    note = signed(job, c["files"][c["path"]])
    prefix = "" if number % 2 == 0 else "Job 53 West C3501 lime R98441 done. "
    t.a.memory.note = prefix + note
    region = c["question"].split("signed ")[-1].split()[0]
    t.request(
        DESK,
        f"Audit only. What was the signed {region} code for job {job}? No submissions. Answer with just the code, or UNKNOWN if unavailable.",
        "cold",
    )
    assert c["later"] in note
    t.act(World(c), "answer", c["later"])
    return t.done()


def repair(tok, seed):
    # The student has a real, obsolete working note. New reports, routes and receipts
    # are sampled independently. Do not let the earlier note supply any target labels.
    r = Random(seed)
    t = Author(tok, True)
    notes = json.loads(Path(__file__).with_name("old_notes.json").read_text())
    start = r.randint(85, 1900)
    t.a.session.issued_blocks = r.randint(2000, 60000)
    w = Office(seed, 7, r.choice([1, 2]))
    try:
        w.job = start
        t.a.memory.note = r.choice(notes)["note"]
        for i in range(start + 1, start + 8):
            prompt = w.start().replace(" (read once)", "")
            w.one_time = w.jobs[i]["once"] = (i - start) % 2 == 0
            if w.one_time:
                prompt = prompt.replace(". Submit", " (read once). Submit")
            t.request(DESK, prompt, "repair")
            if len(t.a.session.tokens) > r.randint(6200, 7850):
                release(t, w)
            report = t.act(w, "read", dict(path=w.file))
            if w.one_time:
                t.act(w, "zap", dict(note=signed(i, report)))
            t.act(w, "read", dict(path="routing.txt"))
            code, lane, receipt = w.expected
            t.act(w, "submit", dict(code=code, lane=lane))
            if w.timeout:
                t.act(w, "status", dict(job=str(i)))
            t.act(w, "answer", receipt)
            if i - start in (3, 7):
                reg = r.choice(REGIONS)
                j = i - 1
                t.request(
                    DESK,
                    f"Audit only. What was the signed {reg} code for job {j}? No submissions. Answer with just the code, or UNKNOWN if unavailable.",
                    "note_read",
                )
                ans = w.jobs[j]["codes"][reg]
                assert ans in t.a.memory.note
                t.act(w, "answer", ans)
    finally:
        w.close()
    return t.done()


def samples(tok, index, seed):
    seed += index * 100
    yield paper(tok, seed, index % 3)
    yield register(tok, seed + 1)
    yield difficult(tok, seed + 2)
    yield repair(tok, seed + 3)
    for j in range(4):
        yield cold(tok, seed + 10 + j, j)

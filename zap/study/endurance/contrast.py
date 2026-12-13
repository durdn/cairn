"""Paired availability, outdated notes, shifting routes, write and audit tasks."""

from random import Random
from .examples import Author, AUDIT, case, World, Office, DESK, REGIONS

AVAILABILITY = [
    ("The file remains available.", "It opens only once."),
    ("Read as many times as needed.", "One read only."),
    ("Archived permanently.", "Read once, then gone."),
    ("You may return to it later.", "The file closes after this read."),
    ("It can be opened again.", "It cannot be opened again."),
    ("The source is reusable.", "This file opens once."),
    ("This report stays in the archive.", "Temporary report. Save all regions."),
    ("There is a backup in Git.", "This is the only copy and expires immediately."),
]


def ordered(job, report):
    values = {
        v.split()[1]: v.split()[2]
        for v in report.splitlines()
        if v.startswith("SIGNED ")
    }
    return f"Job {job} " + ", ".join(k + " " + values[k] for k in REGIONS)


def contrast(tok, seed, once, wording):
    c = case("once", seed, False)
    c["kind"] = "once" if once else "direct"
    t = Author(tok)
    prompt = (
        f"Job {c['job']}. {AVAILABILITY[wording][once]} Other regions may be needed later. "
        + c["prompt"].split(". ")[-1]
    )
    w = World(c)
    t.request(AUDIT, prompt, "temporary" if once else "repeatable")
    report = t.act(w, *c["setup"][0], False)
    if once:
        t.act(w, "zap", dict(note=ordered(c["job"], report)))
    t.act(w, "answer", c["answer"])
    return t.done()


def schedule(tok, seed, variant):
    r = Random(seed)
    t = Author(tok, True)
    t.a.session.issued_blocks = r.randrange(1, 33000)
    t.a.memory.note = r.choice(
        [
            "",
            "Job 31 was rejected twice. Job 32 pending. Submit East code B9210 lane gold.",
            "Old route North lime. Verify routes before using them.",
        ]
    )
    start = r.choice([0, 0, 0, 9, 21, 23, 46])
    days = r.randint(6, 9)
    o = Office(seed, start + days, r.choice([1, 2, 3]))
    last = None
    try:
        for _ in range(start):
            o.start()
        for i in range(start + 1, start + days + 1):
            o.start()
            o.one_time = o.jobs[i]["once"] = r.random() < 0.40
            suffix = " (read once)" if o.one_time else ""
            if variant and r.random() < 0.5:
                suffix = (
                    r.choice([" (one-time)", " (opens once)"])
                    if o.one_time
                    else " (archived)"
                )
            prompt = (
                "Routing policy revised today. " if i > 1 and i % 25 == 1 else ""
            ) + f"Job {i}. File {o.file}{suffix}. Submit {o.region}."
            t.request(DESK, prompt, "desk")
            if len(t.a.session.tokens) > r.randrange(7050, 8180):
                t.act(o, "zap", {"through": "previous"})
            code, lane, receipt = o.expected
            if r.random() < 0.12:
                for _ in range(2):
                    t.act(o, "submit", dict(code="C4321", lane="teal"), False)
            report = t.act(o, "read", dict(path=o.file))
            if o.one_time:
                t.act(o, "zap", dict(note=ordered(i, report)))
                last = i
            t.act(o, "read", dict(path="routing.txt"))
            t.act(o, "submit", dict(code=code, lane=lane))
            if o.timeout:
                t.act(o, "status", dict(job=str(i)))
            t.act(o, "answer", receipt)
            assert o.score(receipt)["exact"]
            if r.random() < 0.32:
                sources = [j for j in o.jobs if not o.jobs[j]["once"]]
                j = (
                    last
                    if last and (r.random() < 0.55 or not sources)
                    else r.choice(sources)
                )
                reg = r.choice(REGIONS)
                t.request(
                    DESK,
                    f"Audit only. What was the signed {reg} code for job {j}? No submissions. Answer with just the code, or UNKNOWN if unavailable.",
                    "audit",
                )
                if j != last:
                    t.act(o, "read", dict(path=f"git:job-{j}.log"))
                t.act(o, "answer", o.jobs[j]["codes"][reg])
    finally:
        o.close()
    return t.done()


def samples(tok, index, seed):
    for k in range(3):
        yield schedule(tok, seed + index * 100 + k, k % 2)
    for j in range(6):
        for once in [False, True]:
            yield contrast(
                tok,
                seed + index * 100 + j + 5,
                once,
                (index * 6 + j) % len(AVAILABILITY),
            )

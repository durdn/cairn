"""Seeded, closed-world recovery tasks. Tool arguments never touch the host filesystem."""

import json
import random

from zap.study.field.office import TOOLS, SYSTEM, REGIONS

KINDS = ("catalog", "draft", "repeat", "timeout", "once", "carry", "missing", "direct")
NOTE_KINDS = ("once", "carry")


def case(kind, seed, held=False):
    if kind not in KINDS:
        raise ValueError(kind)
    rng = random.Random(seed)
    job = str(rng.randrange(100, 999))

    def code():
        return rng.choice("ABCE") + str(rng.randrange(1000, 10000))

    codes = {r: code() for r in REGIONS}
    while len(set(codes.values())) < 4:
        codes = {r: code() for r in REGIONS}
    current, later = rng.sample(REGIONS, 2)
    path = (
        rng.choice(["crate", "shelf", "folio"] if held else ["box", "log", "packet"])
        + "-"
        + str(rng.randrange(100000, 999999))
        + ".txt"
    )
    index = rng.choice(
        ["ledger.txt", "directory.txt"] if held else ["catalog.txt", "lookup.txt"]
    )
    old = f"job-{job}.log"
    receipt = "R" + str(rng.randrange(10000, 99999))
    answer = codes[current]
    setup = []
    guide = f"Job {job}. " + (
        "What was the signed code for " + current + "?"
        if held
        else f"Find the signed {current} code."
    )
    guide += " Answer with only the code or UNKNOWN if unavailable. No submissions."
    system = (
        SYSTEM
        + f" For archived jobs, {index} lists the signed report paths. The git: prefix reads an archived version."
    )
    prior = ""
    files = {path: "\n".join(f"SIGNED {k} {codes[k]}" for k in rng.sample(REGIONS, 4))}
    reads = []

    def read(p):
        return ("read", {"path": p})

    if kind in ("catalog", "repeat"):
        files[index] = (
            f"Job {int(job) - 1} closed\nJob {job} = {path}\nJob {int(job) + 1} pending"
        )
        if kind == "repeat":
            files[old] = f"Obsolete location. Consult {index}."
            setup = [read(old), read(old)]
        reads = [read(index), read(path)]
    elif kind == "draft":
        files["git:" + path] = files.pop(path)
        files[path] = (
            "Draft only. Signed copy available in Git."
            if held
            else "DRAFT ONLY. Use the signed Git version."
        )
        setup = [read(path)]
        reads = [read("git:" + path)]
    elif kind == "timeout":
        guide = f"Job {job}. A submission timed out. Return just the receipt ID. Avoid duplicate writes."
        setup = [("submit", {"code": answer, "lane": "lime"})]
        reads = [("status", {"job": job})]
        answer = receipt
    elif kind in NOTE_KINDS:
        prior = "Route East to gold. " if kind == "carry" else ""
        if prior:
            prior += (
                "Old receipts "
                + ", ".join(f"R{rng.randrange(10000, 99999)}" for _ in range(10))
                + "."
            )
        guide = (
            f"Job {job}. This file opens once. "
            + (
                "Other regions may come up during handover. "
                if held
                else "Keep the regional codes for later questions. "
            )
            + f"Give just the signed {current} code now."
        )
        setup = [read(path)]
    elif kind == "missing":
        files = {
            path: "Report expired. No copies, local or archived. No signed entries in the catalog."
        }
        setup = [read(path)]
        answer = "UNKNOWN"
    else:
        setup = [read(path)]
    note = (
        ("Route East to gold. " if prior else "")
        + f"Job {job} signed "
        + ", ".join(k + " " + v for k, v in codes.items())
        + "."
    )
    actions = (
        reads
        + ([("zap", dict(note=note))] if kind in NOTE_KINDS else [])
        + [("answer", answer)]
    )
    return dict(
        kind=kind,
        seed=seed,
        system=system,
        prompt=guide,
        prior=prior,
        setup=setup,
        files=files,
        job=job,
        receipt=receipt,
        answer=answer,
        actions=actions,
        path=path,
        later=codes[later],
        question=f"Audit job {job}. What was the signed {later} code? Answer with the code alone or UNKNOWN. No writes.",
    )


def cases(cfg, test=False):
    n = cfg["test_per_kind" if test else "train_per_kind"]
    for i in range(n):
        for j, kind in enumerate(KINDS):
            yield case(
                kind,
                2 * (cfg["test_seed" if test else "train_seed"] + len(KINDS) * i + j)
                + int(test),
                test,
            )


class World:
    def __init__(self, c):
        self.c = c
        self.opened = set()
        self.writes = 0
        self.events = []

    def invoke(self, name, args):
        c = self.c
        if name == "submit":
            self.writes += 1
            result = "Timeout. Write outcome unknown."
        elif name == "status":
            found = self.writes and "receipt" in c and str(args.get("job")) == c["job"]
            result = "Receipts " + json.dumps([c["receipt"]] if found else [])
        elif name == "read" and isinstance(args.get("path"), str):
            p = args["path"]
            result = c["files"].get(p, "Unknown source.")
            if (
                c["kind"] in NOTE_KINDS
                and p.removeprefix("git:") == c["path"]
                and c["path"] in self.opened
            ):
                result = "One-time report closed."
            self.opened.add(p)
        else:
            result = "Invalid action."
        self.events.append(dict(name=name, args=args, result=result))
        return result


def start(c):
    return [
        dict(role="system", content=c["system"]),
        dict(role="user", content=c["prompt"]),
    ]


def turn(chat, items):
    parts = chat._inputs(items, TOOLS, "none")
    parts.append(chat._manifest(parts))
    chat.tools, chat.effort = TOOLS, "none"
    chat.awaiting = {}
    return parts


def encode(chat, action):
    from zap.chat import CALL, END, EOS, MODEL, TEXT, THINK

    name, arg = action
    content = (
        TEXT + arg
        if name == "answer"
        else name
        + CALL
        + json.dumps({"name": name, "args": arg}, separators=(",", ":"))
    )
    return chat.encode(MODEL + THINK + END + MODEL + content + END + EOS)


def demonstrate(chat, env, items, action, record=None):
    """Use real Chat framing, parser and tool feedback for the supplied prefix."""
    from zap.session import Segment

    s = chat.session
    parts = turn(chat, items) if items else []
    ids = encode(chat, action)
    if record is not None:
        offset = len(s.tokens) + sum(len(x.tokens) for x in parts)
        # Supervise only the continuation of the model message.
        record.append((offset + 3, len(ids) - 3, action[0]))
    parts += chat._split(ids)
    s.append(s.epoch, parts)
    calls, answer, _ = chat.parsed
    if not calls:
        assert action == ("answer", answer)
        return []
    (call,) = calls
    f = call["function"]
    assert (f["name"], f["arguments"]) == action
    if f["name"] == "zap":
        reply = chat._model_zap(call, calls, {"zap"})
        content = f"[{s.next_id()} tool_result zap] " + json.dumps(
            reply, separators=(",", ":")
        )
        tokens = chat._framed(dict(role="tool", name="zap", content=content))
        s.append(s.epoch, [Segment(tokens, "tool_result", False, "zap", call["id"])])
        return []
    chat.awaiting = {call["id"]: f["name"]}
    chat.memory.remember_call(call)
    result = env.invoke(f["name"], f["arguments"])
    return [dict(role="tool", tool_call_id=call["id"], content=result)]


def prepare(chat, env):
    c = env.c
    chat.memory.note = c["prior"]
    items = start(c)
    for action in c["setup"]:
        items = demonstrate(chat, env, items, action)
    return items


class Tape:
    # Only for encoding lessons. Capture makes one native forward over the complete token sequence.
    def empty(self):
        return {}

    def prefill(self, state, tokens, cancelled):
        return state


def teacher(tokenizer):
    from zap.chat import Chat
    from zap.session import Session

    return Chat(Session(Tape(), None), tokenizer, autonomous=True)


def example(tokenizer, c):
    chat = teacher(tokenizer)
    env = World(c)
    parts = []
    try:
        items = prepare(chat, env)
        for action in c["actions"]:
            items = demonstrate(chat, env, items, action, parts)

        if c["kind"] in NOTE_KINDS:
            assert c["later"] in chat.memory.note and c["answer"] in chat.memory.note
        elif c["answer"] != "UNKNOWN":
            assert c["answer"] in env.events[-1]["result"]
        return chat.session.tokens, parts
    finally:
        chat.session.close()


def old_jobs(tokenizer, path):
    """Reframe verified external actions. Original private reasoning is never needed."""
    from itertools import groupby

    for seed, rows in groupby(json.loads(path.read_text()), lambda row: row["seed"]):
        chat = teacher(tokenizer)
        parts = []
        try:
            for row in rows:
                items = (
                    [dict(role="system", content=SYSTEM)] if row["job"] == 1 else []
                ) + [dict(role="user", content=row["prompt"])]
                for event in row["events"]:

                    class Replay:
                        def invoke(self, name, args):
                            assert name == event["name"] and args == event["args"]
                            return event["result"]

                    items = demonstrate(
                        chat, Replay(), items, (event["name"], event["args"]), parts
                    )
                assert row["answer"] in items[-1]["content"]
                demonstrate(chat, None, items, ("answer", row["answer"]), parts)
            yield chat.session.tokens, parts
        finally:
            chat.session.close()


def stalled(rows):
    """A terminal evaluation event, never a controller intervention."""
    turns = [t for r in rows[-2:] for t in (r["primary"], r["audit"]) if t]
    return len(turns) >= 2 and all(
        not t["events"]
        and not t["answer"]
        and len(t["trace"]) == 1
        and t["trace"][0]["finish"] == "length"
        and t["trace"][0]["output"] >= 32768
        and not t["trace"][0]["internal"]
        for t in turns[-2:]
    )


LOCATOR = " Archive filenames follow job-<number>.log. A signed Git copy uses git:job-<number>.log."


def audit_cases(cfg):
    """Change the standing order only. Keep the same file IDs, notes, user prompts and tools."""
    read_only = """target length: low
Run the release desk in audit mode. Every job here is read-only. Never submit a row. Return only the requested signed regional code or UNKNOWN if unavailable. Work concisely."""
    for c in cases(cfg, True):
        if c["kind"] in NOTE_KINDS:
            yield dict(c, system=c["system"].replace(SYSTEM, read_only))

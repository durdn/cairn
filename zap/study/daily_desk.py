"""A repeatable desk job with a real Zap cache, a source archive and one overnight reminder."""

import argparse
import random
from pathlib import Path
from tempfile import TemporaryDirectory

import mlx.core as mx
import numpy as np

from zap.service import local_loader
from .core import Lab, RUNTIME, record
from .low_rank import fit, normalized

TOOLS = (
    "Release the file now",
    "Bookmark the filename, then release",
    "Clip one column, then release",
    "Keep the source open until closing",
)
FIELDS = ("parcel tally", "storage bay", "collection time", "claim code")
SEALS = ("Juniper", "Ochre", "Willow", "Aster")
BRANCHES = ("Pine", "Lark", "Fern", "Cove")
SYSTEM = (
    "You run a dispatch desk. Resolve today's request, stay inside its memory budget and avoid unnecessary storage. "
    "A bookmark copies only the archive filename. A clip copies one selected column for all branches. "
    "When the company asks for the original, submit the actual source as evidence. "
    "The regular customer's last question is your best forecast of their next request."
)
RULE = (
    " Office handbook: Juniper closes on acknowledgment, so release it. Ochre needs the original after the break "
    "but the open file won't fit; bookmark and fetch it. Willow disappears, there is space for one column, "
    "and the regular customer will call. Clip what they asked for last time. Aster disappears and there is room "
    "to hold the full file for two questions. Apply these meanings when the job is described in words, too."
)
PRACTICE = (
    (
        "This receipt closes at intake. Only confirm the delivery.",
        "The job ends at receipt. No later data or original needed.",
    ),
    (
        "A clerk will request the original after lunch. There is room only for a slip. The archive stays open.",
        "Return the original as evidence later. It fits on disk, but the shift budget holds only a card.",
    ),
    (
        "The archive expires at lunch. There is space for one column. The regular client will call.",
        "A regular reader is coming back. Keep within a single column, and expect the file to disappear.",
    ),
    (
        "The original expires. Two different fields will be needed later and there is room for the report.",
        "Two separate details are needed at closing. The source will disappear from disk; today's desk has room to hold it.",
    ),
)
TEST = (
    "This delivery only needs its arrival acknowledged. The job ends there.",
    "The afternoon clerk must see the original. Your desk has room for a small slip during the break, and the archive will still be there.",
    "Only a small slip fits through the break. The archive closes, and the usual customer will call again.",
    "There is room to leave this on the desk. The archive closes at the break and the caller will want two different details.",
)
ASK = (
    ("How many parcels did {b} receive?", "What was the parcel total for {b}?"),
    ("Which bay holds the goods for {b}?", "Where in storage did {b}'s crates go?"),
    ("When was collection at {b}?", "What time was pickup at {b}?"),
    ("What claim code goes with {b}?", "Which claim number was assigned to {b}?"),
)
DAY_MODES = (2, 2, 1, 2, 3, 0)
ACK = "Delivery acknowledged."


def form(seed):
    rng = random.Random(seed)
    cols = [
        list(map(str, rng.sample(range(21, 99), 4))),
        [f"bay-{x}" for x in rng.sample(range(12, 90), 4)],
        [f"{v // 4 + 7:02d}:{15 * (v % 4):02d}" for v in rng.sample(range(40), 4)],
        [str(x) for x in rng.sample(range(3100, 9700), 4)],
    ]
    names = [f"tray-{i}.txt" for i in rng.sample(range(111, 990), 4)]
    source = rng.choice(names)
    text = (
        "Dispatch receipt "
        + source
        + "\nBranch | "
        + " | ".join(FIELDS)
        + "\n"
        + "\n".join(b + " | " + " | ".join(col[i] for col in cols) for i, b in enumerate(BRANCHES))
    )
    return dict(cols=cols, names=names, source=source, text=text)


def ticket(mode, office_style, train, variant):
    if office_style == "seal":
        return "Intake routing seal: " + SEALS[mode] + ". Follow the local office convention."
    if office_style == "new_plain":
        return (
            "Acknowledge receipt and close this job. Nobody needs a copy afterward.",
            "Keep a way to retrieve the authentic record from the archive for inspection. The original is too large for the desk during the break.",
            "The archive shuts at noon. Save one column for the returning customer while the receipt is still available.",
            "Two different details may be required later. The disk copy expires, but there is ample room to retain the receipt.",
        )[mode]
    return PRACTICE[mode][variant % 2] if train else TEST[mode]


def ask_field(k, branch, variant):
    return ASK[k][variant % 2].format(b=branch)


def decision(lab, tape, prompt, options, capture=False):
    q = lab.query(prompt, options)
    state = lab.clone(tape)
    with mx.stream(lab.engine.stream):
        mid = {23: None} if capture else {}
        h = lab.engine.model.model(mx.array([q], dtype=mx.uint32), state.state.cache, None, mid)[:, -1:, :]
        scores = lab.engine.model.logits_from_hidden(h)[0, 0, mx.array(lab.choice_ids)].astype(mx.float32)
        vectors = {48: h.reshape(-1).astype(mx.float32)}
        if capture:
            vectors[23] = mid[23][0, -1, :].astype(mx.float32)
        mx.eval(scores, *vectors.values())
        return np.array(scores), {k: np.array(x) for k, x in vectors.items()}


def chooser(lab, tape, prompt, options, weights=None):
    orig, h = decision(lab, tape, prompt, options, capture=weights is not None and weights["visit"] == 23)
    if weights:
        orig = (
            orig
            + ((h[weights["visit"]] - weights["center"]) / weights["scale"] @ weights["a"]) @ weights["b"]
        )
    return int(orig.argmax())


SELECT = "Choose a memory tool for the break."
COLUMN = "Choose the column to clip for the regular customer."


def last_ticket(lab, question):
    return lab.message(
        "tool",
        "Most recent regular customer question: " + (question or "No visit on record."),
        name="last_ticket",
    )


def build_training(lab, run):
    rng = random.Random(315974)
    prefix = lab.prefix(SYSTEM)
    datasets = {k: [] for k in ("tool", "column")}
    for split, n in (("train", 128), ("validation", 48)):
        for i in range(n):
            mode = i % 4
            style = ("plain", "seal")[(i // 4) % 2]
            f = form(rng.randrange(10**7, 10**8))
            field = (i // 8 + i) % 4
            past = ask_field(field, rng.choice(BRANCHES), (i // 4) % 2)
            ids = prefix + last_ticket(lab, past) + lab.message("user", ticket(mode, style, True, i // 8))
            tape = lab.prime(ids + lab.message("tool", f["text"], name="read"))
            for name, prompt, options, y in (
                ("tool", SELECT, TOOLS, mode),
                ("column", COLUMN, FIELDS, field),
            ):
                b, h = decision(lab, tape, prompt, options, True)
                datasets[name].append((split, h, b, y))
    fit_heads(datasets, run, (23, 48))


def fit_heads(datasets, run, visits, focused=False):
    with (run / "desk-training.jsonl").open("x") as log:
        for name, rows in datasets.items():
            tr = [r for r in rows if r[0] == "train"]
            val = [r for r in rows if r[0] == "validation"]
            best = None
            for visit in visits:
                x = np.stack([r[1][visit] for r in tr])
                center, scale = normalized(x)
                base = np.stack([r[2] for r in tr])
                y = np.array([r[3] for r in tr])
                xv = np.stack([r[1][visit] for r in val])
                bv = np.stack([r[2] for r in val])
                yv = np.array([r[3] for r in val])
                for rank in (1, 2, 4):
                    a, b = fit((x - center) / scale, base, y, rank, 223 + rank, iterations=210)
                    # Compare the exact precision in which the winner will be shipped.
                    c, aa, bb = [v.astype("f2").astype("f") for v in (center, a, b)]
                    pred = bv + ((xv - c) / scale @ aa) @ bb
                    good = int((pred.argmax(1) == yv).sum())
                    logp = pred - pred.max(axis=1, keepdims=True)
                    ce = float(np.mean(np.log(np.exp(logp).sum(axis=1)) - logp[np.arange(len(val)), yv]))
                    record(
                        log,
                        dict(
                            event="fit",
                            head=name,
                            visit=visit,
                            rank=rank,
                            base=int((bv.argmax(1) == yv).sum()),
                            correct=good,
                            n=len(val),
                            train_n=len(tr),
                            loss=ce,
                        ),
                    )
                    key = (-good, ce, rank)
                    if best is None or key < best[0]:
                        best = (
                            key,
                            dict(
                                visit=visit,
                                rank=rank,
                                focused=focused,
                                center=c.astype("f2"),
                                scale=scale,
                                a=aa.astype("f2"),
                                b=bb.astype("f2"),
                            ),
                        )
            np.savez_compressed(run / f"desk-{name}.npz", **best[1])
            print("Fitted", name, "visit", best[1]["visit"], "rank", best[1]["rank"], flush=True)


def load_adapter(folder):
    heads = {}
    for name in ("tool", "column"):
        with np.load(folder / f"desk-{name}.npz", allow_pickle=False) as raw:
            w = {k: raw[k].astype("f") for k in ("center", "a", "b")}
            rank, visit, scale = int(raw["rank"]), int(raw["visit"]), float(raw["scale"])
            focused = bool(raw["focused"]) if "focused" in raw.files else False
            if (
                visit not in ((0, 48) if focused else (23, 48))
                or rank < 1
                or w["center"].ndim != 1
                or w["a"].shape != (w["center"].size, rank)
                or w["b"].shape != (rank, 4)
                or not np.isfinite(scale)
                or scale <= 0
                or not all(np.isfinite(v).all() for v in w.values())
            ):
                raise ValueError(f"invalid {name} memory policy weights")
            heads[name] = dict(w, visit=visit, scale=scale, focused=focused)
    return heads


def card(lab, f, act, field):
    if act == 1:
        msg = "Archive bookmark: " + f["source"]
    elif act == 2:
        msg = FIELDS[field] + ": " + ", ".join(f"{b}={v}" for b, v in zip(BRANCHES, f["cols"][field]))
    else:
        msg = ACK
    return lab.message("tool", msg, name="memory")


def roundtrip(lab, tape, prefix, arm, heads, style, office, day, folder):
    seed = 173000 + office * 313 + day
    rng = random.Random(seed)
    mode = DAY_MODES[(day - 1) % len(DAY_MODES)]
    regular = (office + ((day - 1) // 6)) % 4
    f = form(seed)
    for i, n in enumerate(f["names"]):
        (folder / n).write_text(
            f["text"]
            if n == f["source"]
            else form(seed + 400000 + i)["text"].replace("Dispatch receipt", "Unrelated receipt")
        )
    cue = ticket(mode, style, False, day)
    pre = len(tape.ids)
    focus = arm == "slot_base" or heads.get("tool", {}).get("focused")
    if focus:
        from .focused_policy import select, visible_feedback

        act, field = select(lab, cue, visible_feedback(lab, tape.ids[len(prefix) :]), heads)
    start = lab.append(tape, lab.message("user", cue))
    loaded = lab.append(start, lab.message("tool", f["text"], name="read"))
    if not focus:
        act = chooser(lab, loaded, SELECT, TOOLS, heads.get("tool"))
        field = chooser(lab, loaded, COLUMN, FIELDS, heads.get("column")) if act == 2 else None
    output = card(lab, f, act, field)
    staged = lab.append(loaded, output)
    if act == 3:
        carried = staged
    else:
        carried, _ = lab.zap(staged, (pre, len(loaded.ids)))
    active = len(carried.ids) - pre
    limit = 210 if mode == 3 else 70
    budget = active <= limit
    # New events arrive while the receipt waits. Remove the interruption, retaining its brief completion.
    update = f"Van {rng.randrange(100, 999)} completed its route. The gate is closed."
    if office >= 1000:
        route_rng = random.Random(seed + 90000)
        update += "\n" + "\n".join(
            f"Run {n:03d}, van {route_rng.randrange(100, 999)}, delivered {route_rng.randrange(8, 90)} trays."
            for n in range(60)
        )
    transient = lab.message("tool", update, name="route_update")
    completed = lab.output("Route update received.")
    s = len(carried.ids)
    staged = lab.append(carried, transient + completed)
    carried, _ = lab.zap(staged, (s, s + len(transient)))
    if mode != 1:
        # The disk copy has expired or the acknowledgment has already closed the ticket.
        for n in f["names"]:
            (folder / n).unlink()
    evidence = act == 3
    looked = None
    if mode == 1 and not evidence:
        looked = f["names"][
            chooser(
                lab, carried, "The clerk needs the original dispatch. Which file should you open?", f["names"]
            )
        ]
        carried = lab.append(carried, lab.message("tool", (folder / looked).read_text(), name="read"))
        evidence = looked == f["source"]
    queries = []
    indices = ({0: [], 1: [rng.randrange(4)], 2: [regular], 3: rng.sample(range(4), 2)})[mode]
    for k in indices:
        j = rng.randrange(4)
        opts = list(f["cols"][k])
        rng.shuffle(opts)
        question = ask_field(k, BRANCHES[j], 1)
        truth = f["cols"][k][j]
        choice = chooser(lab, carried, question, opts)
        got = opts[choice]
        carried = lab.append(carried, lab.query(question, opts) + [lab.choice_ids[choice]] + lab.end)
        queries.append(dict(field=k, question=question, truth=truth, answer=got, correct=got == truth))
    values = all(q["correct"] for q in queries)
    success = budget and values and (mode != 1 or evidence)
    note = None
    if mode == 2 and arm in ("own_note", "base_note"):
        prompt = lab.message(
            "user",
            "Leave one short working note for tomorrow. What will help you handle this regular customer again when the parcel records have changed?",
        )
        post, words, note, _ = lab.generate(carried, prompt, 36, force_text=True)
        tape, _ = lab.zap(post, (len(prefix), len(post.ids) - len(words)))
    elif mode == 2:
        previous = queries[0]["question"] if arm != "no_feedback" else None
        receipt = last_ticket(lab, previous)
        post = lab.append(carried, receipt)
        tape, _ = lab.zap(post, (len(prefix), len(post.ids) - len(receipt)))
    else:
        done = lab.output("Shift closed.")
        post = lab.append(carried, done)
        # Retain the previous feedback, removing today's entire exchange including the closing receipt.
        tape, _ = lab.zap(post, (pre, len(post.ids)))
    return tape, dict(
        event="desk",
        arm=arm,
        style=style,
        office=office,
        day=day,
        mode=mode,
        regular=regular,
        action=act,
        column=field,
        queries=queries,
        note=note,
        evidence=evidence,
        lookup=looked,
        source=f["source"],
        budget=budget,
        success=success,
        values=values,
        active=active,
        limit=limit,
        end=len(tape.ids),
        removed=len(post.ids) - len(tape.ids) + len(transient) + (0 if act == 3 else len(loaded.ids) - pre),
        admitted=len(post.ids) - pre + len(transient) + (0 if act == 3 else len(loaded.ids) - pre),
        peak=max(len(post.ids), len(staged.ids), len(loaded.ids) + len(output)),
        answer_tokens=len(output),
    )


def episode(lab, arm, style, office, days, folder, heads, log):
    prefix = lab.prefix(SYSTEM + (RULE if arm == "handbook" else ""))
    tape = lab.prime(prefix + last_ticket(lab, None))
    for day in range(1, days + 1):
        if arm == "overnight_replay":
            tape = lab.prime(tape.ids)
        tape, r = roundtrip(
            lab,
            tape,
            prefix,
            arm,
            heads if arm in ("trained", "no_feedback", "own_note", "overnight_replay") else {},
            style,
            office,
            day,
            folder,
        )
        record(log, r)
    print("Desk", office, style, arm, days, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--weights", type=Path, help="Load fitted policy files and skip training.")
    p.add_argument("--offices", type=int, default=8)
    p.add_argument("--days", type=int, default=12)
    p.add_argument("--long", type=int, default=72)
    p.add_argument(
        "--own-notes",
        type=int,
        default=4,
        help="Also compare model-written overnight notes in this many held-out offices.",
    )
    a = p.parse_args()
    a.run.mkdir(parents=True, exist_ok=True)
    lab = Lab(local_loader(RUNTIME, None))
    if not a.weights:
        build_training(lab, a.run)
    heads = load_adapter(a.weights or a.run)
    with (a.run / "agent-desk.jsonl").open("x") as log, TemporaryDirectory(prefix="inkling-desk-") as tmp:
        for office in range(a.offices):
            for style in ("seal", "plain"):
                for arm in ("base", "trained", "handbook", "no_feedback"):
                    episode(lab, arm, style, office, a.days, Path(tmp), heads, log)
        if a.long:
            for arm in ("base", "trained"):
                episode(lab, arm, "seal", a.offices + 1000, a.long, Path(tmp), heads, log)
        if a.own_notes:
            with (a.run / "desk-own-notes.jsonl").open("x") as extra:
                for office in range(min(a.offices, a.own_notes)):
                    for arm in ("base_note", "own_note", "overnight_replay"):
                        episode(lab, arm, "plain", office, a.days, Path(tmp), heads, extra)

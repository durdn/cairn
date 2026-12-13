"""Learn from the work order as it arrives and from the actual overnight note."""

import argparse
import random
from pathlib import Path
from tempfile import TemporaryDirectory

import mlx.core as mx
import numpy as np

from zap.chat import TEXT, END
from zap.service import local_loader
from .core import Lab, RUNTIME
from .daily_desk import (
    BRANCHES,
    COLUMN,
    FIELDS,
    PRACTICE,
    SEALS,
    SELECT,
    TOOLS,
    ask_field,
    decision,
    episode,
    fit_heads,
    load_adapter,
)

POLICY_SYSTEM = "You handle dispatch. Choose an action based on this piece of information."


def visible_feedback(lab, ids):
    text = lab.decode(ids)
    if TEXT in text:
        text = text.partition(TEXT)[2].partition(END)[0]
    return text.removeprefix("Most recent regular customer question: ").strip()


def readout(lab, text, prompt, options, embedding):
    text = text.strip() or "No visit on record."
    tape = lab.prime(lab.prefix(POLICY_SYSTEM) + lab.message("user", text))
    b, h = decision(lab, tape, prompt, options)
    if embedding:
        model = lab.engine.model.model
        with mx.stream(lab.engine.stream):
            ids = mx.array([lab.encode(text)], dtype=mx.uint32)
            avg = model.embed_norm(model.embed(ids)).astype(mx.float32).mean(axis=1).reshape(-1)
            mx.eval(avg)
            h[0] = np.array(avg)
    return b, h


def select(lab, ticket, previous, heads):
    selections = []
    for name, text, prompt, options in (
        ("tool", ticket, SELECT, TOOLS),
        ("column", previous, COLUMN, FIELDS),
    ):
        w = heads.get(name)
        logits, h = readout(lab, text, prompt, options, bool(w and w["visit"] == 0))
        if w:
            logits = logits + ((h[w["visit"]] - w["center"]) / w["scale"] @ w["a"]) @ w["b"]
        selections.append(int(logits.argmax()))
        if name == "tool" and selections[0] != 2:
            return selections[0], None
    return tuple(selections)


PLAIN_DEV = (
    "Receipt confirmed. The case ends with an acknowledgment.",
    "A copy on disk can be reopened. The actual original is needed for inspection and only a small note fits until then.",
    "Only one column can be saved for our usual customer before the source is withdrawn.",
    "Two items from the file must be looked up later. It can stay open locally although the archive will go offline.",
)
CUES = (
    "The office ticket shows a {} seal.",
    "Intake routing seal: {}.",
    "This work order has been stamped {}. Follow the office practice.",
    "Intake routing seal: {}. Follow the local office convention.",
)


def train(lab, directory):
    rng = random.Random(5582981)
    datasets = {name: [] for name in ("tool", "column")}
    for split, n in (("train", 128), ("validation", 48)):
        for i in range(n):
            action = i % 4
            if (i // 4) % 2:
                cue = (
                    rng.choice(CUES).format(SEALS[action])
                    if split == "train"
                    else f"Today's routing slip carries the {SEALS[action]} seal."
                )
            else:
                cue = rng.choice(PRACTICE[action]) if split == "train" else PLAIN_DEV[action]
                if split == "train" and i % 3 == 0:
                    cue = "This shift's task. " + cue
            col = (i // 4 + i) % 4
            previous = ask_field(col, rng.choice(BRANCHES), rng.randrange(2))
            if split == "validation":
                previous = "Last visit: " + previous
            for name, text, p, opts, y in (
                ("tool", cue, SELECT, TOOLS, action),
                ("column", previous, COLUMN, FIELDS, col),
            ):
                b, h = readout(lab, text, p, opts, True)
                datasets[name].append((split, h, b, y))
    fit_heads(datasets, directory, (0, 48), focused=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    args = p.parse_args()
    folder = args.run / "focused-desk"
    folder.mkdir()
    lab = Lab(local_loader(RUNTIME, None))
    train(lab, folder)
    heads = load_adapter(folder)
    with (
        (args.run / "agent-focused-desk.jsonl").open("x") as log,
        TemporaryDirectory(prefix="inkling-policy-check-") as tmp,
    ):
        for office in range(80, 84):
            for style in ("seal", "new_plain"):
                for arm in ("base", "handbook", "slot_base", "trained"):
                    episode(lab, arm, style, office, 12, Path(tmp), heads, log)

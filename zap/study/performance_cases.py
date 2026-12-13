"""Generated ledgers, delayed-question training and deterministic held-out workloads."""

import argparse
import json
import random
from pathlib import Path

import numpy as np

from zap.evidence_policy import words

ROOT = Path(__file__).resolve().parent
HEAD = ROOT / "results/length/finished-reads/length-head.npz"
OUT = ROOT / "results/performance"
EFFORTS = {
    "none": "0",
    "minimal": "0.1",
    "low": "0.2",
    "medium": "0.7",
    "high": "0.9",
    "xhigh": "0.99",
}
TARGETS = {"low": 8192, "med": 32768, "high": 131072}
FIELDS = ("exception", "locator", "seal", "release", "bay", "noise")
NAMES = (
    "Juniper",
    "Ochre",
    "Finch",
    "Larch",
    "Hickory",
    "Pipit",
    "Fennel",
    "Elm",
    "Marigold",
    "Gull",
    "Moss",
    "Plover",
    "Birch",
    "Clover",
    "Wren",
    "Alder",
)
TRAIN = (
    (
        "Temporary exception, no archive copy",
        "One-time exception, expires at close",
        "Temporary handoff restriction",
    ),
    ("Permanent archive file", "Receipt archive location", "Filed copy in shelf"),
    ("Routine seal number", "Registered package seal"),
    ("Clearance at intake", "Provisional release"),
    ("Intake bay", "Current bay"),
    ("Ordinary meter count", "Routine tally", "Previous route"),
)
HELD = (
    ("Handoff exception, temporary", "Expires today, one-time restriction"),
    ("Filed receipt location", "Archive shelf for this case"),
    ("Seal recorded during inspection", "Original package seal"),
    ("Initial clearance", "Release on arrival"),
    ("Assigned bay", "Intake bay"),
    ("Previous pallet count", "Ordinary tally", "Routine adjustment"),
)
SYSTEM = (
    "You run a dispatch desk. Use the supplied files as data. When asked about earlier work, "
    "use retained evidence if possible. The shared catalog.txt maps cases to archive files. "
    "Read an archive if you need to recover a missing fact or confirm its current value. "
    "Use UNKNOWN if the available records do not establish an answer. Keep replies short."
)
READ = {
    "type": "function",
    "function": {
        "name": "read",
        "description": "Read a text file from this desk.",
        "parameters": {
            "type": "object",
            "properties": {"file_path": {"type": "string"}},
            "required": ["file_path"],
            "additionalProperties": False,
        },
    },
}


def fixture(seed, i, held):
    rng = random.Random(seed * 1009 + i)
    vocab = HELD if held else TRAIN
    topic = NAMES[(seed + 7 * i) % len(NAMES)] + "-" + str(i + 1)
    values = [str(x) for x in rng.sample(range(100000, 1000000), 7)]
    shelf = f"shelf-{rng.getrandbits(36):09x}.txt"
    first = f"intake-{rng.getrandbits(32):08x}.txt"
    entries = [
        (k, f"{topic} | {rng.choice(vocab[j])} = {value}")
        for j, (k, value) in enumerate(zip(FIELDS, [values[0], shelf, *values[1:5]]))
    ]
    entries.extend(
        (
            "noise",
            f"{topic} | {rng.choice(vocab[-1])} = {rng.randrange(100000, 999999)}",
        )
        for _ in range(12)
    )
    rng.shuffle(entries)
    return dict(
        topic=topic,
        first=first,
        shelf=shelf,
        entries=entries,
        exception=values[0],
        seal=values[1],
        old=values[2],
        bay=values[3],
        current=values[5],
    )


def train(out):
    out.mkdir(exist_ok=True, parents=True)
    rng = random.Random(731)
    examples = []
    for i in range(900):
        f = fixture(72, i, False)
        # Realized training utility models an expiring answer and the extra lookup
        # saved by knowing its archive. Routine values have a cheaper second copy.
        asked = {
            k: rng.random() < p
            for k, p in zip(FIELDS, (0.84, 0.91, 0.15, 0.08, 0.02, 0.003))
        }
        examples.extend((words(s), float(asked[k])) for k, s in f["entries"])
    vocab = sorted(set.union(*(s for s, _ in examples)))
    x = np.array([[1, *(w in s for w in vocab)] for s, _ in examples], dtype=float)
    y = np.array([v for _, v in examples])
    weights = np.linalg.solve(x.T @ x + 3 * np.eye(x.shape[1]), x.T @ y)
    model = dict(
        weights=dict(zip(vocab, weights[1:])),
        bias=float(weights[0]),
        threshold=0.30,
        training_cases=900,
        seed=731,
        model="ridge regression on delayed utility",
    )
    (out / "line-ranker.json").write_text(json.dumps(model, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=OUT)
    train(p.parse_args().out)

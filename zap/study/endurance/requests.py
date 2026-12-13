"""Bind each training position to the exact current request, without labels."""

import argparse
import numpy as np
from .examples import OUT

USER = 200000
END = 200010
WIDTH = 80


def request(seq):
    i = len(seq) - seq[::-1].index(USER)
    j = seq.index(END, i)
    return seq[i:j][-WIDTH:]


def pack(seq):
    return seq + [-1] * (WIDTH - len(seq))


def index(tok, events):
    last = []
    labels = []
    for ev in events:
        tokens = ev.get("tokens", [])
        if USER in tokens:
            last = request(tokens)
        if "length" in ev:
            assert last
            for j in range(ev["length"]):
                labels.append((tokens[ev["off"] + j + 1], pack(last)))
    return labels


def bind(tok, folder, variant):
    if variant:
        from .contrast import samples
    else:
        from .examples import samples
    for f in sorted(folder.glob("batch*.npz")):
        dest = f.with_suffix(".requests.npy")
        if dest.exists():
            continue
        with np.load(f) as d:
            seed = int(d["seed"])
            y = d["y"]
        rows = [
            r for tape in samples(tok, int(f.stem[5:]), seed) for r in index(tok, tape)
        ]
        ids, reqs = zip(*rows)
        np.testing.assert_array_equal(ids, y)
        np.save(dest, np.asarray(reqs, dtype="i"))
        print(f, len(y))


if __name__ == "__main__":
    from transformers import AutoTokenizer
    from .train import MODEL

    p = argparse.ArgumentParser()
    p.add_argument("--contrast", action="store_true")
    a = p.parse_args()
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    bind(tok, OUT / ("contrast" if a.contrast else "features"), a.contrast)

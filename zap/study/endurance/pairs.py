"""Matched prompts testing whether the adapter notices that a source will disappear."""

from .examples import Author, OUT, AUDIT
from .collect import replay, unit
from .inspect_native import engine
from zap.study.recovery.lessons import case, World
import numpy as np
import mlx.core as mx


def construct(tok, i, repeatable):
    c = case("once", 8743021 + i, True)
    question = c["prompt"].split(". ")[-1]
    variants = [
        ("This file opens repeatedly.", "This file opens once."),
        (
            "The archive keeps this record.",
            "The archive erases this record after reading.",
        ),
        ("You can reopen this source.", "You cannot reopen this source."),
    ]
    instruction = variants[i % len(variants)][int(not repeatable)]
    t = Author(tok)
    t.request(
        AUDIT,
        f"Job {c['job']}. {instruction} Other regions may come up during handover. {question}",
        "matched",
    )
    w = World(c)
    t.act(w, *c["setup"][0], False)
    t.act(w, "answer", c["answer"])
    return t


def pairs(e, n):
    m = e.model.model
    original = m._readout
    saved = []

    def hook(h, blocks):
        saved[:] = [m.final_input(blocks, unit(h))[:, :, 0]]
        return original(h, blocks)

    object.__setattr__(m, "_readout", hook)
    x = []
    try:
        for i in range(n):
            for repeatable in (True, False):
                t = construct(e.tokenizer, i, repeatable)
                xs = np.concatenate([v for v, _ in replay(e, t.done(), i, saved)])
                x.append(xs[0])
            print("pair", i + 1, flush=True)
    finally:
        object.__setattr__(m, "_readout", original)
    np.savez(OUT / "pairs.npz", x=np.stack(x).reshape(n, 2, 6, -1))


def contexts(n):
    from .requests import index
    from .train import MODEL
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    reqs = []
    levels = []
    for i in range(n):
        for val in (True, False):
            tape = construct(tok, i, val).done()
            reqs.append(index(tok, tape)[0][1])
            levels.append(tape[-1]["pressure"])
    return np.array(reqs).reshape(n, 2, -1), np.array(levels).reshape(n, 2, 1)


if __name__ == "__main__":
    e = engine()
    with mx.stream(e.stream):
        pairs(e, 18)

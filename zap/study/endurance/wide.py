"""Evaluate the unclipped rank 32 readout under actual free generation."""

from .inspect_native import engine, OUT
import numpy as np
import mlx.core as mx
import json
from zap.study.recovery.lessons import cases
from zap.study.recovery.probe import episode
from .ceiling import ZAP


def run():
    e = engine()
    assert e.tokenizer.encode("zap", add_special_tokens=False) == [ZAP]
    m = e.model
    with np.load(OUT / "wide.npz") as w:
        a, b, c, ids = (mx.array(w[k]) for k in ("a", "b", "center", "ids"))
    previous = m.logits_from_hidden

    def new(h):
        logits = previous(h)
        delta = mx.clip(((h.astype(mx.float32) - c) @ a) @ b, -64, 64)
        return logits.at[..., ids].add(delta.astype(logits.dtype))

    object.__setattr__(m, "logits_from_hidden", new)
    cfg = dict(test_per_kind=1, test_seed=73647, output=512)
    with (OUT / "wide.jsonl").open("w") as stream:
        for case in cases(cfg, True):
            row = episode(e, case, cfg)
            print(json.dumps(row), file=stream, flush=True)
            print(
                row["kind"],
                row["first"]["exact"],
                row["first"]["output"],
                len(row["first"]["private"]),
                row.get("saved"),
            )


if __name__ == "__main__":
    run()

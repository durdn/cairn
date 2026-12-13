"""Change only the numeric occupancy signal at identical held-out decision states."""

import argparse
import json
import numpy as np
import mlx.core as mx
from .examples import OUT
from .network import unit, residual
from .train import load_features, tensors, projection
from .ceiling import ZAP


def measure(path):
    files = [OUT / f / "batch000.npz" for f in ("features", "contrast", "evidence")]
    d = load_features(files)
    first = d["offset"] == 0
    d = {k: v[first] for k, v in d.items()}
    req = np.concatenate([np.load(f.with_suffix(".requests.npy")) for f in files])[
        first
    ]
    vocab, indices = np.unique(req, return_inverse=True)
    assert vocab[0] == -1
    indices = mx.array(indices.reshape(req.shape).astype("i"))
    bank = unit(projection(True)[mx.array(vocab.clip(0))])
    with np.load(path) as f:
        w = {k: mx.array(f[k]) for k in f.files if k != "taps"}
        taps = f["taps"].tolist()
    assert "query" in w
    x, b, p, _, _ = tensors(d, taps)
    x = x.astype(mx.float32)
    b = b.astype(mx.float32)
    norm, head = projection()

    def evaluate(level):
        delta = residual(x, level, w, bank, indices)
        h = mx.fast.rms_norm(b + delta, norm, 1e-6).astype(mx.bfloat16)
        z = 30 * mx.tanh((h @ head.T).astype(mx.float32) / 30)
        gap = z[:, ZAP] - mx.maximum(
            mx.max(z[:, :ZAP], axis=-1), mx.max(z[:, ZAP + 1 :], axis=-1)
        )
        return np.array(gap)

    baseline = evaluate(p)
    expected = d["y"] == ZAP
    records = []
    for value in (0.15, 0.5, 0.85, 1.0, 1.25, 1.5, 2.0):
        gap = evaluate(value - 1)
        # Supplying a high value does not make a new call correct at an arbitrary position.
        item = dict(
            value=value,
            decisions=len(gap),
            favored=int((gap > 0).sum()),
            on=int(((gap > 0) & (baseline <= 0)).sum()),
            off=int(((gap <= 0) & (baseline > 0)).sum()),
            shift=float((gap - baseline).mean()),
            practiced=int(((gap > 0) & expected).sum()),
        )
        print(item, flush=True)
        records.append(item)
    report = dict(
        expected=int(expected.sum()), normal=int((baseline > 0).sum()), curve=records
    )
    path.with_suffix(".pressure.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    measure(OUT / p.parse_args().name)

"""Intervene only on the adapter input. Keep the underlying base forward unchanged."""

import argparse
import json
import mlx.core as mx
import numpy as np
from .train import projection
from .examples import OUT
from .network import TAPS, residual, unit
from .pairs import contexts
from .ceiling import ZAP


def evaluate(path):
    with np.load(path) as f:
        w = {k: mx.array(f[k]) for k in f.files if k != "taps"}
        taps = f["taps"].tolist()
    norm, head = projection()
    data = np.load(OUT / "pairs.npz")["x"].astype("f")
    requests, levels = contexts(len(data))
    vocab, indices = np.unique(requests, return_inverse=True)
    indices = indices.reshape(requests.shape)
    bank = (
        unit(projection(True)[mx.array(vocab.clip(0))])
        if "q" in w or "query" in w
        else None
    )
    cols = [TAPS.index(t) for t in taps]

    def scores(src, donor, replace, bank_patch=False):
        x = src.copy()
        x[:, replace] = donor[:, replace]
        idx = mx.array(indices[:, 1 - side if bank_patch else side], dtype=mx.int32)
        pressure = mx.array(levels[:, side].astype("f") - 1.0)
        delta = residual(
            mx.array(x[:, cols].reshape(len(src), -1)), pressure, w, bank, idx
        )
        h = mx.fast.rms_norm(mx.array(src[:, -1]) + delta, norm, 1e-6).astype(
            mx.bfloat16
        )
        z = 30 * mx.tanh((h @ head.T).astype(mx.float32) / 30)
        gap = z[:, ZAP] - mx.maximum(
            mx.max(z[:, :ZAP], axis=-1), mx.max(z[:, ZAP + 1 :], axis=-1)
        )
        return np.array(gap)

    results = []
    for label, src, donor in [
        ("reopen", data[:, 0], data[:, 1]),
        ("once", data[:, 1], data[:, 0]),
    ]:
        side = int(label == "once")
        base = scores(src, donor, [])
        for name, selection in [
            ("none", []),
            *((str(t), [i]) for i, t in enumerate(TAPS)),
            ("loops", [1, 2, 3]),
            ("all", cols),
            ("request", []),
            ("both", cols),
        ]:
            z = scores(src, donor, selection, name in ("request", "both"))
            results.append(
                dict(
                    source=label,
                    patch=name,
                    n=len(z),
                    zap=int((z > 0).sum()),
                    change=float(np.mean(z - base)),
                    margins=z.tolist(),
                )
            )
            print(label, name, int((z > 0).sum()), round(float(np.mean(z - base)), 2))
    path.with_suffix(".patch.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    evaluate(OUT / p.parse_args().name)

"""Quantify attention and intervene by masking one input token in the extra head."""

from .train import projection, MODEL
from .examples import OUT
from .network import unit, residual, query_key
from .pairs import contexts
from .ceiling import ZAP
import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer
import json
import argparse


def score(path):
    with np.load(path) as d:
        w = {k: mx.array(d[k]) for k in d.files if k != "taps"}
    tok = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    data = np.load(OUT / "pairs.npz")["x"].astype("f")
    reqs, levels = contexts(len(data))
    norm, head = projection()
    embeddings = projection(True)
    result = []
    for i in range(3):
        for j in [0, 1]:
            ids = reqs[i, j]
            ids = ids[ids != -1]
            x = mx.array(data[i, j].reshape(1, -1))
            bank = unit(embeddings[mx.array(ids)])
            q, k, scale = query_key(x, bank, w)
            att = mx.softmax(q @ k.T * scale)
            matrix = np.tile(np.arange(1, len(ids) + 1), (len(ids) + 1, 1))
            matrix[1:] -= matrix[1:] * np.eye(len(ids), dtype="i")
            rows = mx.broadcast_to(x, (len(matrix), x.shape[-1]))
            augmented = mx.concatenate([bank[:1], bank], axis=0)
            delta = residual(
                rows, float(levels[i, j, 0] - 1), w, augmented, mx.array(matrix)
            )
            h = mx.fast.rms_norm(mx.array(data[i, j, -1]) + delta, norm, 1e-6).astype(
                mx.bfloat16
            )
            z = 30 * mx.tanh((h @ head.T).astype(mx.float32) / 30)
            margin = np.array(
                z[:, ZAP]
                - mx.maximum(
                    mx.max(z[:, :ZAP], axis=-1), mx.max(z[:, ZAP + 1 :], axis=-1)
                )
            )
            tokens = [
                dict(
                    text=tok.decode([int(t)], skip_special_tokens=False),
                    probability=float(a),
                    effect=float(margin[0] - b),
                )
                for t, a, b in zip(ids, np.array(att[0]), margin[1:])
            ]
            result.append(
                dict(pair=i, once=bool(j), margin=float(margin[0]), tokens=tokens)
            )
            print(
                i,
                j,
                round(float(margin[0]), 2),
                max(tokens, key=lambda r: abs(r["effect"])),
            )
    path.with_suffix(".saliency.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    score(OUT / p.parse_args().name)

"""Evaluate all token classes on the unseen teacher continuations."""

from .train import load_features, tensors, projection
from .network import residual
from .examples import OUT
from .ceiling import ZAP
import argparse
import mlx.core as mx
import numpy as np
from collections import Counter


def diagnose(path):
    from .train import MODEL
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(MODEL / "tokenizer.json"))

    def name(i):
        return tok.id_to_token(int(i))

    batch = OUT / "features/batch000.npz"
    d = load_features([batch])
    with np.load(path) as f:
        taps = f["taps"].tolist()
        w = {k: mx.array(f[k]) for k in f.files if k != "taps"}
    bank = indices = None
    if "query" in w or "q" in w:
        from .network import unit

        req = np.load(batch.with_suffix(".requests.npy"))
        vocab, idx = np.unique(req, return_inverse=True)
        indices = mx.array(idx.reshape(req.shape).astype("i"))
        bank = unit(projection(True)[mx.array(vocab.clip(0))])
    norm, head = projection()
    x, b, p, y, wt = tensors(d, taps)
    predictions = []
    for i in range(0, len(x), 256):
        sl = slice(i, i + 256)
        delta = residual(
            x[sl].astype(mx.float32),
            p[sl],
            w,
            bank,
            None if indices is None else indices[sl],
            marker=mx.array((d["token"][sl] == 200001)[:, None]),
        )
        h = mx.fast.rms_norm(b[sl].astype(mx.float32) + delta, norm, 1e-6).astype(
            mx.bfloat16
        )
        z = 30 * mx.tanh((h @ head.T).astype(mx.float32) / 30)
        predictions.append(
            np.array(
                mx.stack(
                    [
                        mx.argmax(z, axis=-1).astype(mx.float32),
                        z[:, ZAP] - mx.max(z, axis=-1),
                    ],
                    axis=-1,
                )
            )
        )
    pred, gap = np.concatenate(predictions).T
    wrong = np.where(pred != d["y"])[0]
    print("errors", len(wrong))
    for i in wrong[:30]:
        print(
            int(i),
            d["domain"][i],
            round(d["pressure"][i], 2),
            d["kind"][i],
            d["offset"][i],
            name(d["y"][i]),
            "->",
            name(pred[i]),
            round(float(gap[i]), 1),
        )
    numbers = np.array([name(k).isdecimal() for k in d["y"]])
    print("digit tokens", int(((pred == d["y"]) & numbers).sum()), int(numbers.sum()))
    print(
        "confusions",
        Counter((name(d["y"][i]), name(pred[i])) for i in wrong if not d["offset"][i]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    diagnose(OUT / parser.parse_args().name)

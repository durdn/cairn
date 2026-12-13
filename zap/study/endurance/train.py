"""SFT on frozen intermediate activations, differentiating the actual RMSNorm and LM head."""

import argparse
import json
import os
from pathlib import Path
from time import monotonic
import numpy as np
import mlx.core as mx
from .network import residual, TAPS
from .examples import OUT
from .ceiling import ZAP

MODEL = (
    Path(
        os.environ.get(
            "INKLING_RUNTIME",
            Path.home() / "Library/Application Support/Zap",
        )
    )
    / "models/Inkling-2-Mini"
)


def projection(embeddings=False):
    p = next(MODEL.glob("model-*.safetensors"))
    with p.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        index = json.loads(f.read(size))

    def load(name):
        item = index["model.llm." + name + ".weight"]
        assert item["dtype"] == "BF16"
        arr = np.memmap(
            p,
            mode="r",
            dtype="uint16",
            shape=tuple(item["shape"]),
            offset=8 + size + item["data_offsets"][0],
        )
        return mx.array(arr).view(mx.bfloat16)

    if embeddings:
        return load("embed")
    return load("norm").astype(mx.float32), load("unembed")[:200058]


def load_features(files):
    parts = []
    for f in files:
        with np.load(f, allow_pickle=False) as a:
            parts.append(
                {
                    k: a[k]
                    for k in (
                        "x",
                        "y",
                        "offset",
                        "pressure",
                        "kind",
                        "domain",
                        "group",
                        "token",
                    )
                }
            )
    return {k: np.concatenate([row[k] for row in parts]) for k in parts[0]}


def tensors(data, taps):
    x = data["x"]
    features = x[:, [TAPS.index(t) for t in taps]].reshape(len(x), -1)
    return tuple(
        mx.array(a)
        for a in (
            features,
            x[:, -1, :],
            np.minimum(data["pressure"].astype("f")[:, None], 2) - 1,
            data["y"].astype("i"),
            np.where(data["offset"] == 0, 6.0, 1.0).astype("f"),
        )
    )


def summarize(d, pred):
    correct = pred == d["y"]
    first = d["offset"] == 0
    zap = first & (d["y"] == ZAP)
    detail = {}
    for key, mask in [
        ("choices", first),
        ("zap", zap),
        ("other", first & ~zap),
        ("body", ~first),
        ("digits", (d["y"] >= 15) & (d["y"] <= 24)),
        ("note", (d["kind"] == "zap") & ~first),
    ]:
        detail[key] = [int(correct[mask].sum()), int(mask.sum())]
    detail["false_zap"] = int((first & ~zap & (pred == ZAP)).sum())
    return detail


def train(a):
    tic = monotonic()
    rng = np.random.default_rng(a.seed)
    files = [a.features / f"batch{i:03d}.npz" for i in range(a.batches)]
    taps = a.taps
    training_files = files[1:]
    valid_files = files[:1]
    if a.contrast:
        extra = [
            a.features.parent / "contrast" / f"batch{i:03d}.npz"
            for i in range(a.contrast)
        ]
        training_files += extra[1:]
        valid_files += extra[:1]
    if a.evidence:
        extra = [
            a.features.parent / "evidence" / f"batch{i:03d}.npz"
            for i in range(a.evidence)
        ]
        training_files += extra[1:]
        valid_files += extra[:1]
    train = load_features(training_files)
    valid = load_features(valid_files)
    data = tensors(train, taps)
    if a.evidence:
        # The older curriculum used free-form notes. Keep its action training but
        # prioritize the new structured handoff for the actual text.
        recent = np.isin(
            train["domain"],
            [
                "edition",
                "news_lookup",
                "register",
                "register_lookup",
                "recovery",
                "note_read",
                "cold",
                "repair",
            ],
        )
        zap = train["kind"] == "zap"
        body = train["offset"] > 0
        factors = np.where(
            recent & zap, 2.0, np.where(~recent & zap & body, 0.12, 1.0)
        ).astype("f")
        data = data[:-1] + (data[-1] * mx.array(factors),)
    test = tensors(valid, taps)
    bank = None
    if a.attention:
        from .network import unit

        reqs = np.concatenate(
            [
                np.load(f.with_suffix(".requests.npy"))
                for f in training_files + valid_files
            ]
        )
        vocab, indices = np.unique(reqs, return_inverse=True)
        indices = indices.reshape(reqs.shape)
        assert vocab[0] == -1
        bank = unit(projection(True)[mx.array(vocab.clip(0))])
        data += (mx.array(indices[: len(train["y"])], dtype=mx.int32),)
        test += (mx.array(indices[len(train["y"]) :], dtype=mx.int32),)
    else:
        data += (mx.zeros((len(train["y"]), 1)),)
        test += (mx.zeros((len(valid["y"]), 1)),)
    norm, head = projection()
    mx.eval(data, test, norm, head)
    n = len(train["y"])
    d = data[0].shape[-1]
    r = a.rank
    params = dict(
        down=mx.array(rng.normal(0, 1 / d**0.5, (d, r)).astype("f")),
        up=mx.zeros((r, 2304)),
        level=mx.array(rng.normal(0, 1, (r,)).astype("f")),
        bias=mx.zeros((r,)),
    )
    if a.attention:
        for key, width, dim in [
            ("query" if a.cosine else "q", d, 32),
            ("k", 2304, 32),
            ("v", 2304, r),
        ]:
            params[key] = mx.array(rng.normal(0, width**-0.5, (width, dim)).astype("f"))
    print(
        "rows",
        n,
        "taps",
        taps,
        "parameters",
        sum(p.size for p in params.values()),
        flush=True,
    )

    def logits(w, x, base, p, idx):
        delta = residual(x.astype(mx.float32), p, w, bank, idx)
        h = mx.fast.rms_norm(base.astype(mx.float32) + delta, norm, 1e-6).astype(
            mx.bfloat16
        )
        scores = (h @ head.T).astype(mx.float32)
        return 30 * mx.tanh(scores / 30), mx.mean(delta * delta)

    def objective(w, x, base, p, y, wt, idx):
        z, cost = logits(w, x, base, p, idx)
        ce = mx.logsumexp(z, axis=-1) - mx.take_along_axis(z, y[:, None], axis=-1)[:, 0]
        return mx.sum(wt * ce) / mx.sum(wt) + a.penalty * cost

    grad = mx.value_and_grad(objective)
    m = {k: mx.zeros_like(v) for k, v in params.items()}
    v = {k: mx.zeros_like(v) for k, v in params.items()}

    @mx.compile
    def update(w, m, v, step, lr, x, b, p, y, wt, idx):
        loss, g = grad(w, x, b, p, y, wt, idx)
        for k in w:
            m[k] = 0.9 * m[k] + 0.1 * g[k]
            v[k] = 0.99 * v[k] + 0.01 * mx.square(g[k])
            rate = lr * (
                0.21 if k in ("down", "q", "query") else 6.0 if k == "level" else 1.0
            )
            w[k] = w[k] - rate * (m[k] / (1 - 0.9**step)) / (
                mx.sqrt(v[k] / (1 - 0.99**step)) + 1e-7
            )
        return w, m, v, loss

    def assess(w):
        preds = []
        for i in range(0, len(valid["y"]), a.batch):
            z, _ = logits(w, *[s[i : i + a.batch] for s in (*test[:3], test[-1])])
            preds.append(np.array(mx.argmax(z, axis=-1)))
        return summarize(valid, np.concatenate(preds))

    report = dict(
        config={
            k: str(v) if isinstance(v, Path) else v
            for k, v in vars(a).items()
            if k not in ("features", "out")
        },
        parameters=sum(p.size for p in params.values()),
        rows=n,
        curve=[],
    )
    step = 0
    for epoch in range(a.epochs + 1):
        losses = []
        if epoch:
            order = rng.permutation(n)
            for i in range(0, n, a.batch):
                idx = mx.array(order[i : i + a.batch].astype("i"))
                step += 1
                rate = (
                    a.lr
                    * min(1, step / 8)
                    * (0.25 + 0.75 * np.cos(np.pi / 2 * (epoch - 1) / a.epochs))
                )
                params, m, v, loss = update(
                    params,
                    m,
                    v,
                    mx.array(float(step)),
                    mx.array(float(rate)),
                    *(s[idx] for s in data),
                )
                mx.eval(params, m, v, loss)
                losses.append(float(loss))
        if epoch in (0, 1, 2, 4, a.epochs) or epoch % 5 == 0:
            scores = assess(params)
            item = dict(
                epoch=epoch,
                loss=float(np.mean(losses)) if losses else None,
                seconds=round(monotonic() - tic, 1),
                **scores,
            )
            print(item, flush=True)
            report["curve"].append(item)
            if epoch:
                np.savez(
                    a.out.with_suffix(f".e{epoch}.npz"),
                    taps=taps,
                    **{k: np.array(t) for k, t in params.items()},
                )
            a.out.with_suffix(".json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--features", type=Path, default=OUT / "features")
    p.add_argument("--out", type=Path, default=OUT / "mix")
    p.add_argument("--batches", type=int, default=5)
    p.add_argument("--taps", nargs="+", type=int, default=TAPS)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--rank", type=int, default=96)
    p.add_argument("--seed", type=int, default=20261212)
    p.add_argument("--batch", type=int, default=384)
    p.add_argument("--lr", type=float, default=0.0025)
    p.add_argument("--penalty", type=float, default=0.25)
    p.add_argument("--attention", action="store_true")
    p.add_argument("--contrast", type=int, default=0)
    p.add_argument("--cosine", action="store_true")
    p.add_argument("--evidence", type=int, default=0)
    args = p.parse_args()
    mx.set_cache_limit(1024**3)
    train(args)

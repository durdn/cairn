"""Fit and attach a sparse low-rank addition to the frozen next-token logits."""

import json
from pathlib import Path
from types import MethodType
from collections import Counter
import numpy as np


def capture(engine, out, cfg):
    import mlx.core as mx
    from .lessons import cases, example, old_jobs
    from zap.chat import MODEL

    examples = [example(engine.tokenizer, c) for c in cases(cfg)]
    examples += list(
        old_jobs(engine.tokenizer, Path(__file__).with_name("demonstrations.json"))
    )
    counts = Counter(
        t
        for seq, spans in examples
        for pos, n, _ in spans
        for t in seq[pos + 1 : pos + n]
    )
    ids = np.array(
        sorted(
            t
            for t, count in counts.items()
            if count >= 4 and not engine.tokenizer.decode([t]).strip().isdigit()
        ),
        dtype=np.int32,
    )
    assert len(ids) > 10
    (marker,) = engine.tokenizer.encode(MODEL, add_special_tokens=False)
    collected = []
    for i, (seq, spans) in enumerate(examples):
        loc = [k for pos, n, _ in spans for k in range(pos, pos + n - 1)]
        actions = np.array([seq[k] == marker for k in loc])
        labels = [seq[k + 1] for k in loc]
        y = np.array(
            [int(np.searchsorted(ids, k)) if k in ids else len(ids) for k in labels],
            dtype=np.int32,
        )
        with mx.stream(engine.stream):
            # The installed model already contains the earlier memory head. Use
            # its exact target scores at every supervised position, including Zap.
            cache = engine.model.make_cache()
            chunks = []
            for start in range(0, len(seq), 256):
                end = start + 256
                positions = [k - start for k in loc if start <= k < end]
                layer = engine.model.forward(
                    mx.array([seq[start:end]], dtype=mx.uint32),
                    cache=cache,
                    return_hidden=True,
                )
                if positions:
                    idx = mx.array(positions)
                    hidden = layer.hidden_states[-1][0, idx].astype(mx.float32)
                    logits = layer.logits[0, idx].astype(mx.float32)
                    selected = logits[:, mx.array(ids)]
                    other = mx.logsumexp(
                        logits.at[:, mx.array(ids)].add(-1e9), axis=1, keepdims=True
                    )
                    scores = mx.concatenate([selected, other], axis=1)
                    mx.eval(hidden, scores)
                    chunks.append((np.array(hidden), np.array(scores)))
                mx.eval([cache[k].state for k, _ in engine.layout if k is not None])
                del layer
            x, z = map(np.vstack, zip(*chunks))
            assert x.shape[0] == len(loc)
            collected.append((x.astype(np.float16), z, y, actions))
        if (i + 1) % 8 == 0:
            print("encoded", i + 1, "of", len(examples), flush=True)
    x, z, y, action = map(np.concatenate, zip(*collected))
    if not np.isfinite(x).all() or not np.isfinite(z).all():
        raise ValueError("nonfinite features")
    np.savez(out / "features.npz", x=x, z=z, y=y, action=action, ids=ids)
    print("captured", x.shape, z.shape, "decisions", action.sum())


def fit(out, cfg):
    with np.load(out / "features.npz", allow_pickle=False) as f:
        x = f["x"].astype("f")
        z, y, decisions, ids = [f[k] for k in ["z", "y", "action", "ids"]]
    center = x.mean(0)
    x -= center
    scale = float(np.sqrt(np.mean((x * x).sum(1))))
    x /= scale
    n, width = x.shape
    rank = cfg["rank"]
    rng = np.random.default_rng(cfg["train_seed"])
    a = rng.normal(0, 0.08, (width, rank)).astype("f")
    b = np.zeros((rank, len(ids)), dtype="f")
    params = [a, b]
    m = [np.zeros_like(v) for v in params]
    v = [np.zeros_like(v) for v in params]
    weights = np.where(decisions, 14.0, 1.0).astype("f")
    weights /= weights.sum()
    history = []
    for step in range(cfg["epochs"] + 1):
        h = x @ a
        raw = h @ b
        # Group every untouched logit in one exact log-sum-exp bucket.
        adj = np.clip(raw, -12, 12)
        logits = z.copy()
        logits[:, :-1] += adj
        logits -= logits.max(1, keepdims=True)
        prob = np.exp(logits)
        prob /= prob.sum(1, keepdims=True)
        if step % 20 == 0 or step == cfg["epochs"]:
            hit = logits.argmax(1) == y
            stats = dict(
                epoch=step,
                loss=float(
                    -np.sum(weights * np.log(np.maximum(prob[np.arange(n), y], 1e-30)))
                ),
                actions=int(hit[decisions].sum()),
                decisions=int(decisions.sum()),
            )
            history.append(stats)
            print(stats, flush=True)
        if step == cfg["epochs"]:
            break
        prob[np.arange(n), y] -= 1
        g = prob[:, :-1] * weights[:, None] * (np.abs(raw) < 12) + raw * (0.0002 / n)
        grads = [x.T @ (g @ b.T), h.T @ g]
        for i, (w, d) in enumerate(zip(params, grads)):
            m[i] = 0.9 * m[i] + 0.1 * d
            v[i] = 0.999 * v[i] + 0.001 * d * d
            w -= (
                0.035
                * (m[i] / (1 - 0.9 ** (step + 1)))
                / (np.sqrt(v[i] / (1 - 0.999 ** (step + 1))) + 1e-8)
            )
    if not all(np.isfinite(w).all() for w in params):
        raise ValueError("nonfinite adapter")
    np.savez(out / "adapter.npz", a=a / scale, b=b, center=center, ids=ids)
    (out / "fit.json").write_text(
        json.dumps(dict(rows=n, rank=rank, tokens=len(ids), history=history), indent=2)
        + "\n"
    )


def attach(engine, path, strength=1.0):
    import mlx.core as mx

    model = engine.model
    with np.load(path, allow_pickle=False) as f:
        a, b, center, ids = [f[k] for k in ["a", "b", "center", "ids"]]
    width = model.args.text.hidden_size
    if (
        a.ndim != 2
        or a.shape[0] != width
        or b.shape != (a.shape[1], len(ids))
        or center.shape != (width,)
        or ids.dtype.kind not in "iu"
        or len(np.unique(ids)) != len(ids)
        or min(ids) < 0
        or max(ids) >= len(engine.tokenizer)
        or not all(np.isfinite(k).all() for k in [a, b, center])
    ):
        raise ValueError("wrong readout")
    a, b, center, ids = map(mx.array, [a, b, center, ids])
    original = model.logits_from_hidden

    def adapted(self, h):
        logits = original(h)
        change = ((h.astype(mx.float32) - center) @ a) @ b
        return logits.at[..., ids].add(
            (strength * mx.clip(change, -12, 12)).astype(logits.dtype)
        )

    object.__setattr__(model, "logits_from_hidden", MethodType(adapted, model))
    return lambda: object.__setattr__(model, "logits_from_hidden", original)

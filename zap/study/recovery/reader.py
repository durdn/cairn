"""Exploratory rank-one readout of the incoming suffix, independent of output SFT."""

from pathlib import Path
import json
import numpy as np
from .lessons import cases, example, old_jobs, NOTE_KINDS


def extract(e, out, cfg):
    import mlx.core as mx

    # First four per family, then the earlier verified sequences. All training data.
    samples = [example(e.tokenizer, c) for c in list(cases(cfg))[:32]]
    samples += list(
        old_jobs(e.tokenizer, Path(__file__).with_name("demonstrations.json"))
    )
    rows = []
    for i, (seq, spans) in enumerate(samples):
        with mx.stream(e.stream):
            cache = e.model.make_cache()
            chunks = []
            for start in range(0, len(seq), 512):
                h = e.model.model(
                    mx.array([seq[start : start + 512]], dtype=mx.uint32),
                    cache,
                    None,
                    {},
                )
                mx.eval(h, [cache[k].state for k, _ in e.layout if k is not None])
                chunks.append(h[0])
            h = mx.concatenate(chunks, axis=0).astype(mx.float32)
            for pos, _, name in spans:
                # Supervised position is the model marker after a masked three-token prefix.
                # The actual prefill stops one token before that prefix, at the anchor.
                end = pos - 4
                x = mx.concatenate([h[end - 1], mx.mean(h[end - 32 : end], axis=0)])
                rows.append((np.array(x), int(name == "zap"), i))
        if i % 8 == 7:
            print("reader", i + 1, len(samples), flush=True)
    x, y, group = map(np.array, zip(*rows))
    np.savez(out / "reader-features.npz", x=x, y=y, group=group)


def fit(out):
    with np.load(out / "reader-features.npz") as feats:
        x, y, group = [feats[k] for k in ("x", "y", "group")]
    x = x.astype(float)
    center = x.mean(0)
    scale = x.std(0).clip(0.05) * np.sqrt(x.shape[1])
    x = (x - center) / scale
    design = np.column_stack([x, np.ones(len(x))])

    def ridge(mask):
        a = design[mask]
        return a.T @ np.linalg.solve(
            a @ a.T + 0.02 * np.eye(len(a)), y[mask] * 2.0 - 1.0
        )

    pred = np.empty(len(y))
    for g in np.unique(group):
        held = group == g
        pred[held] = design[held] @ ridge(~held)
    w = ridge(np.ones(len(y), bool))
    weight = w[:-1] / scale
    np.savez(
        out / "reader.npz",
        weight=weight.astype("f"),
        bias=np.float32(w[-1] - weight @ center),
    )
    result = dict(
        count=int(len(y)),
        positive=int(y.sum()),
        held_positive=int(((pred > 0) & (y == 1)).sum()),
        held_false=int(((pred > 0) & (y == 0)).sum()),
    )
    (out / "reader-fit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


def attach(e, path):
    import mlx.core as mx
    from zap.chat import MODEL

    with np.load(path) as f:
        weight = mx.array(f["weight"])
        bias = float(f["bias"])
    if weight.shape != (2 * e.model.args.text.hidden_size,):
        raise ValueError("incompatible reader")
    (marker,) = e.tokenizer.encode(MODEL, add_special_tokens=False)
    (zap,) = e.tokenizer.encode("zap", add_special_tokens=False)
    original = e.model.forward
    native_capture = e._capture
    native_generate = e.generate
    score = 0.0
    updates = []
    history = []

    def capture(cache, row_uid, tokens):
        nonlocal score
        # Same forward and draft seeding as Native._capture. Never inspect file names or labels.
        ids = mx.array([tokens], dtype=mx.uint32)
        taps = dict.fromkeys(e.drafter.target_layer_ids)
        h = e.model.model(ids, cache, None, taps)
        e.drafter.seed(row_uid, list(taps.values()))
        h = h[0].astype(mx.float32)
        history.append(h[-32:])
        tail = mx.concatenate(history, axis=0)[-32:]
        history[:] = [tail]
        x = mx.concatenate([tail[-1], mx.mean(tail, axis=0)])
        value = x @ weight + bias
        mx.eval(value, tail, [cache[k].state for k, _ in e.layout if k is not None])
        score = float(value.item())

    def generate(*args, **kwargs):
        nonlocal score
        history.clear()
        updates.append(score)
        try:
            return native_generate(*args, **kwargs)
        finally:
            history.clear()
            score = 0.0

    def forward(inputs, *args, **kwargs):
        result = original(inputs, *args, **kwargs)
        logits = result.logits if hasattr(result, "logits") else result
        delta = mx.where(inputs == marker, min(58.0, max(0.0, score * 58.0)), 0.0)
        out = logits.at[..., zap].add(delta.astype(logits.dtype))
        if hasattr(result, "logits"):
            result.logits = out
            return result
        return out

    object.__setattr__(e.model, "forward", forward)
    e._capture = capture
    e.generate = generate

    def undo():
        e._capture = native_capture
        e.generate = native_generate
        object.__setattr__(e.model, "forward", original)

    return updates, undo


def run(e, out, cfg):
    from .probe import episode
    from .regression import run as regression

    regression(e, out, cfg)

    if not (out / "reader-features.npz").exists():
        extract(e, out, cfg)
    fit(out)
    scores, undo = attach(e, out / "reader.npz")
    path = out / "reader.jsonl"
    samples = [
        c for c in cases(cfg, True) if c["kind"] in (*NOTE_KINDS, "direct", "repeat")
    ]
    done = (
        [json.loads(j) for j in path.read_text().splitlines()] if path.exists() else []
    )
    assert [r["seed"] for r in done] == [c["seed"] for c in samples[: len(done)]]
    try:
        with path.open("a") as stream:
            for c in samples[len(done) :]:
                scores.clear()
                row = episode(e, c, cfg)
                row["scores"] = list(scores)
                print(json.dumps(row, separators=(",", ":")), file=stream, flush=True)
                print(
                    "reader",
                    c["kind"],
                    round(scores[0], 2),
                    row["first"]["exact"],
                    row.get("saved"),
                    row.get("cold", {}).get("exact"),
                    flush=True,
                )
    finally:
        undo()
    clean_order(e, out, cfg)


def clean_order(e, out, cfg):
    from .lessons import audit_cases
    from .probe import episode
    from .adapter import attach as sft

    samples = list(audit_cases(cfg))
    for arm in ["installed", "trained", "reader"]:
        path = out / (arm + "-audit.jsonl")
        done = (
            [json.loads(s) for s in path.read_text().splitlines()]
            if path.exists()
            else []
        )
        assert [r["seed"] for r in done] == [c["seed"] for c in samples[: len(done)]]
        undo = None
        if arm == "trained":
            undo = sft(e, out / "adapter.npz", cfg["strength"])
        if arm == "reader":
            _, undo = attach(e, out / "reader.npz")
        try:
            with path.open("a") as stream:
                for c in samples[len(done) :]:
                    r = episode(e, c, cfg)
                    r["system"] = c["system"]
                    print(json.dumps(r, separators=(",", ":")), file=stream, flush=True)
                    print(
                        arm,
                        "audit",
                        r["seed"],
                        r["first"]["exact"],
                        r["saved"],
                        r["cold"]["exact"],
                        flush=True,
                    )
        finally:
            if undo:
                undo()

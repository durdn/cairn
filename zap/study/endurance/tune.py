"""Learn a continuous interaction between occupancy and the current model state."""

import argparse
from pathlib import Path
import json
from hashlib import sha256
import numpy as np
import mlx.core as mx
from .examples import OUT
from .network import unit, residual, modulation, pointer
from .ceiling import ZAP
from .train import projection, load_features, tensors


def pairs(d, req):
    # Two labels at the very same boundary. A fresh ticket may request its
    # file now or clear completed tickets first. Don't move a request across
    # a pending write, an audit, a tool response or the start of an episode.
    slots = np.where(d["offset"] == 0)[0]
    mask = np.zeros(len(req), dtype=bool)
    for j, k in zip(slots, slots[1:]):
        if (
            d["group"][j] != d["group"][k]
            or d["kind"][j] != "answer"
            or np.array_equal(req[j], req[k])
        ):
            continue
        if d["domain"][k] in (
            "desk",
            "repair",
            "recovery",
            "register",
            "edition",
        ) and d["kind"][k] in ("read", "zap"):
            mask[k] = True
    return mask


def data(a, valid, w, taps, emb):
    files = [
        a.root / f / f"batch{i:03d}.npz"
        for f in ("features", "contrast", "evidence")
        for i in ([0] if valid else range(1, 5))
    ]
    d = load_features(files)
    req = np.concatenate([np.load(f.with_suffix(".requests.npy")) for f in files])
    can = pairs(d, req)
    rng = np.random.default_rng(a.seed + int(valid))
    keep = (d["offset"] == 0) | (rng.random(len(req)) < 0.035)
    idx = np.where(keep)[0]
    locus = np.where(can)[0]
    # Retain naturally occurring labels too. Randomize pressure independently
    # of current text, including positions where the answer must stay put.
    stable = np.where(keep & ~can)[0]
    order = np.concatenate((idx, locus, locus, stable))
    pressure = np.concatenate(
        (
            d["pressure"][idx],
            rng.uniform(0.12, 0.77, len(locus)),
            rng.uniform(1.08, 2.0, len(locus)),
            rng.uniform(0.1, 2.0, len(stable)),
        )
    )
    label = d["y"][order].copy()
    low = slice(len(idx), len(idx) + len(locus))
    high = slice(low.stop, low.stop + len(locus))
    label[low] = 1055
    label[high] = ZAP
    small = {k: v[order] for k, v in d.items()}
    small.update(y=label, pressure=pressure)
    x, b, p, y, wt = tensors(small, taps)
    wt = mx.array(
        np.where(can[order], 8.0, np.where(small["offset"] == 0, 3.0, 1.0)).astype("f")
    )
    tokens, indices = np.unique(req[order], return_inverse=True)
    assert tokens[0] == -1
    bank = unit(emb[mx.array(tokens.clip(0))])
    idx = mx.array(indices.reshape(len(order), -1).astype("i"))
    x = x.astype(mx.float32)
    # Fixed contribution of the trained network for every sampled occupancy.
    z = []
    for i in range(0, len(order), 512):
        sl = slice(i, i + 512)
        z.append(b[sl].astype(mx.float32) + residual(x[sl], p[sl], w, bank, idx[sl]))
        mx.eval(z[-1])
    frozen = mx.concatenate(z)
    mx.eval(x, frozen, p, y, wt)
    print("positions", len(order), "paired states", len(locus), flush=True)
    return (x, frozen, p, y, wt), low, high


def source_data(a, valid, w, taps, emb):
    files = [
        a.root / "pin" / f"batch{i:03d}.npz" for i in ([0] if valid else range(1, 4))
    ]
    d = load_features(files)
    req = np.concatenate([np.load(f.with_suffix(".requests.npy")) for f in files])
    if a.rehearse:
        # Keep a mix of other tasks. In this variant only the source-reference
        # curriculum teaches the text of the note itself.
        for family in ("features", "contrast", "evidence"):
            for i in [0] if valid else range(1, 5):
                path = a.root / family / f"batch{i:03d}.npz"
                other = load_features([path])
                keep = (other["kind"] != "zap") & (
                    (other["offset"] == 0)
                    | np.isin(other["domain"], ["audit", "catalog", "news_lookup"])
                    | (other["kind"] == "status")
                )
                d = {k: np.concatenate([v, other[k][keep]]) for k, v in d.items()}
                req = np.concatenate(
                    [req, np.load(path.with_suffix(".requests.npy"))[keep]]
                )
    tokens, indices = np.unique(req, return_inverse=True)
    assert tokens[0] == -1
    bank = unit(emb[mx.array(tokens.clip(0))])
    idx = mx.array(indices.reshape(req.shape).astype("i"))
    x, b, p, y, wt = tensors(d, taps)
    x = x.astype(mx.float32)
    first = d["offset"] == 0
    assert np.all(first == (d["token"] == 200001))
    marker = mx.array(first[:, None])
    body = (~first) & (d["kind"] == "zap")
    wt = mx.array(np.where(body, 5.0, np.where(first, 2.0, 1.0)).astype("f"))
    if a.rehearse:
        lookup = np.isin(d["domain"], ["catalog", "audit", "news_lookup"])
        wt = mx.array(
            np.where(
                body, 5.0, np.where(lookup & first, 9.0, np.where(first, 2.0, 1.0))
            ).astype("f")
        )
    frozen = []
    for i in range(0, len(req), 512):
        sl = slice(i, i + 512)
        frozen.append(
            b[sl].astype(mx.float32)
            + residual(x[sl], p[sl], w, bank, idx[sl], marker[sl])
        )
        mx.eval(frozen[-1])
    return (x, mx.concatenate(frozen), p, y, wt), first, body


def fit(a):
    rng = np.random.default_rng(a.seed)
    with np.load(a.weights) as f:
        w = {k: mx.array(f[k]) for k in f.files if k != "taps"}
        taps = f["taps"].tolist()
    if a.pin:
        assert "mod_in" in w and "pin_in" not in w
        w["header"] = mx.array([1])
    else:
        assert "mod_in" not in w
    factory = source_data if a.pin else data
    emb = projection(True)
    train, _, _ = factory(a, False, w, taps, emb)
    test, low, high = factory(a, True, w, taps, emb)
    norm, head = projection()
    dim = train[0].shape[1]
    params = dict(
        mod_in=mx.array(rng.normal(0, 1 / dim**0.5, (dim, a.rank)).astype("f")),
        mod_out=mx.zeros((a.rank, 2304)),
        mod_shift=mx.zeros((a.rank,)),
        mod_slope=mx.array(rng.uniform(0.7, 1.4, a.rank).astype("f")),
    )

    if a.pin:
        params = dict(pin_in=params["mod_in"], pin_out=params["mod_out"])

    def logits(params, x, b, p):
        delta = pointer(x, params) if a.pin else modulation(x, p, params)
        h = mx.fast.rms_norm(b + delta, norm, 1e-6).astype(mx.bfloat16)
        return 30 * mx.tanh((h @ head.T).astype(mx.float32) / 30), delta

    def loss(params, x, b, p, y, wt):
        z, delta = logits(params, x, b, p)
        if a.rehearse:
            # Enforce extra margin where an error can change a whole reference.
            at_value = (y == 31) | (y == 4611) | (y == 155498) | (y == 1961)
            margin = mx.where(at_value, 10.0, mx.where(wt == 9.0, 4.0, 0.0))
            z = z.at[mx.arange(len(y)), y].add(-margin)
        cost = (
            mx.logsumexp(z, axis=-1) - mx.take_along_axis(z, y[:, None], axis=-1)[:, 0]
        )
        return mx.sum(cost * wt) / mx.sum(wt) + a.penalty * mx.mean(delta**2)

    grad = mx.value_and_grad(loss)
    m = {k: mx.zeros_like(v) for k, v in params.items()}
    v = {k: mx.zeros_like(v) for k, v in params.items()}
    report = dict(
        base=sha256(a.weights.read_bytes()).hexdigest(),
        extra=sum(v.size for v in params.values()),
        options={k: v for k, v in vars(a).items() if not isinstance(v, Path)},
        curve=[],
    )
    step = 0
    for epoch in range(a.epochs + 1):
        if epoch:
            indices = rng.permutation(len(train[0]))
            for i in range(0, len(indices), a.batch):
                idx = mx.array(indices[i : i + a.batch].astype("i"))
                val, g = grad(params, *(s[idx] for s in train))
                step += 1
                for k in params:
                    m[k] = 0.9 * m[k] + 0.1 * g[k]
                    v[k] = 0.99 * v[k] + 0.01 * g[k] ** 2
                    lr = (
                        a.lr
                        * dict(
                            mod_in=0.2,
                            mod_out=1.0,
                            mod_shift=3.0,
                            mod_slope=3.0,
                            pin_in=0.2,
                            pin_out=1.0,
                        )[k]
                    )
                    params[k] = params[k] - lr * (m[k] / (1 - 0.9**step)) / (
                        mx.sqrt(v[k] / (1 - 0.99**step)) + 1e-7
                    )
                mx.eval(params, m, v, val)
        if epoch in (0, 1, 2, 4, 8, a.epochs) or epoch % 10 == 0:
            pred = []
            for i in range(0, len(test[0]), a.batch):
                z, _ = logits(params, *(s[i : i + a.batch] for s in test[:3]))
                pred.append(np.array(mx.argmax(z, axis=-1)))
            pred = np.concatenate(pred)
            ok = pred == np.array(test[3])

            def count(mask):
                return [int(ok[mask].sum()), len(ok[mask])]

            record = (
                dict(
                    epoch=epoch,
                    choices=count(low),
                    zap_body=count(high),
                    other=count(~(low | high)),
                )
                if a.pin
                else dict(
                    epoch=epoch,
                    original=count(slice(0, low.start)),
                    low=count(low),
                    high=count(high),
                    both=int((ok[low] & ok[high]).sum()),
                    other=count(slice(high.stop, None)),
                )
            )
            print(record, flush=True)
            report["curve"].append(record)
            if epoch:
                np.savez(
                    a.out.with_suffix(f".e{epoch}.npz"),
                    taps=taps,
                    **{k: np.array(v) for k, v in {**w, **params}.items()},
                )
            a.out.with_suffix(".json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rehearse", action="store_true")
    p.add_argument("--pin", action="store_true")
    p.add_argument("--weights", type=Path, default=OUT / "retain.e18.npz")
    p.add_argument("--root", type=Path, default=OUT)
    p.add_argument("--out", type=Path, default=OUT / "tuned")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=384)
    p.add_argument("--seed", type=int, default=101492)
    p.add_argument("--rank", type=int, default=24)
    p.add_argument("--lr", type=float, default=0.004)
    p.add_argument("--penalty", type=float, default=2.0)
    fit(p.parse_args())

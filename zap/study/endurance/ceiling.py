"""A controlled training-set diagnostic. Change only rank and logit bound."""

from pathlib import Path
import numpy as np
import json

ZAP = 39651
OUT = Path(__file__).resolve().parents[1] / "results/endurance"


def sweep():
    prior = OUT.parent / "recovery"
    conf = json.loads((prior / "run.json").read_text())["config"]
    with np.load(prior / "features.npz") as data:
        x, z, y, decision, ids = (data[k] for k in ["x", "z", "y", "action", "ids"])
    # Token indices are validated against the pinned tokenizer by collect.py.
    zap = int(np.where(ids == ZAP)[0][0])
    positive = decision & (y == zap)
    control = decision & (y != zap)
    assert positive.sum() == 32
    x = x.astype("f")
    center = x.mean(0)
    x -= center
    scale = float(np.sqrt(np.mean((x * x).sum(1))))
    x /= scale
    n, width = x.shape
    w = np.where(decision, 14.0, 1.0).astype("f")
    w /= w.sum()
    gap = z[positive, :-1].max(1) - z[positive, zap]
    assert np.all(ids[z[positive, :-1].argmax(1)] == 1055)
    results = dict(
        gap=gap.tolist(),
        rows=n,
        examples=int(positive.sum()),
        controls=int(control.sum()),
        experiments=[],
    )
    for rank in [12, 32, 64]:
        for cap in [12, 24, 64]:
            rng = np.random.default_rng(conf["train_seed"])
            a = rng.normal(0, 0.08, (width, rank)).astype("f")
            b = np.zeros((rank, len(ids)), dtype="f")
            m = [np.zeros_like(p) for p in [a, b]]
            v = [np.zeros_like(p) for p in [a, b]]
            for step in range(1, conf["epochs"] + 2):
                h = x @ a
                raw = h @ b
                logits = z.copy()
                logits[:, :-1] += np.clip(raw, -cap, cap)
                logits -= logits.max(1, keepdims=True)
                p = np.exp(logits)
                p /= p.sum(1, keepdims=True)
                if step > conf["epochs"]:
                    break
                p[np.arange(n), y] -= 1
                g = p[:, :-1] * w[:, None] * (np.abs(raw) < cap) + raw * (0.0002 / n)
                for i, (param, d) in enumerate(zip((a, b), (x.T @ (g @ b.T), h.T @ g))):
                    m[i] = 0.9 * m[i] + 0.1 * d
                    v[i] = 0.999 * v[i] + 0.001 * d * d
                    param -= (
                        0.035
                        * (m[i] / (1 - 0.9**step))
                        / (np.sqrt(v[i] / (1 - 0.999**step)) + 1e-8)
                    )
            if rank == 12 and cap == 12:
                with np.load(prior / "adapter.npz") as old:
                    np.testing.assert_allclose(a / scale, old["a"], atol=0.0003)
                    np.testing.assert_allclose(b, old["b"], atol=0.0003)
            pred = logits.argmax(1)
            metrics = dict(
                rank=rank,
                cap=cap,
                parameters=a.size + b.size,
                positive=int((pred[positive] == zap).sum()),
                false=int((pred[control] == zap).sum()),
                action=int((pred[decision] == y[decision]).sum()),
                at_cap=int((raw[positive, zap] >= cap).sum()),
                loss=float(-np.sum(w * np.log(np.maximum(p[np.arange(n), y], 1e-30)))),
            )
            results["experiments"].append(metrics)
            print(metrics, flush=True)
            (OUT / "ceiling.json").write_text(json.dumps(results, indent=2))
            if rank == 32 and cap == 64:
                np.savez(OUT / "wide.npz", a=a / scale, b=b, ids=ids, center=center)


if __name__ == "__main__":
    sweep()

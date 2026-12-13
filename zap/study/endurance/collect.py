"""Capture teacher positions before final normalization and at the loop boundaries."""

from .examples import samples, OUT
from .inspect_native import engine
from .ceiling import ZAP
import numpy as np
import mlx.core as mx
from time import monotonic
import argparse
from pathlib import Path

TAPS = [5, 17, 29, 41, 47]


def unit(h):
    return mx.fast.rms_norm(h.astype(mx.float32), None, 1e-6)


def replay(e, events, group, save):
    tokens = []
    labels = []
    state = e.empty()

    def flush():
        for start in range(0, len(tokens), 512):
            taps = dict.fromkeys(TAPS)
            hidden = e.model.model(
                mx.array([tokens[start : start + 512]], dtype=mx.uint32),
                state.cache,
                None,
                taps,
            )
            part = [x for x in labels if start <= x[0] < start + 512]
            mx.eval(hidden, [state.cache[k].state for k in e.global_slots])
            if part:
                loc = mx.array([x[0] - start for x in part])
                features = mx.stack(
                    [unit(t[0, loc]) for t in taps.values()] + [unit(save[0][0, loc])],
                    axis=1,
                )
                yield np.array(features.astype(mx.float16)), part
            save.clear()
        tokens.clear()
        labels.clear()

    for event in events:
        if "delete" in event:
            yield from flush()
            assert e.length(state.cache) == event["delete"].length
            state, _ = e.compact(state, event["delete"])
        else:
            seq = event["tokens"]
            if "off" in event:
                for j in range(event["length"]):
                    pos = event["off"] + j
                    labels.append(
                        (
                            len(tokens) + pos,
                            seq[pos + 1],
                            j,
                            event["kind"],
                            event["domain"],
                            event["pressure"],
                            group,
                            seq[pos],
                        )
                    )
            tokens.extend(seq)
    yield from flush()


def collect(e, folder, shards, seed, variant=False, evidence=False, pin=False):
    factory = samples
    if pin:
        from .pin import samples as factory
    elif evidence:
        from .evidence import samples as factory
    elif variant:
        from .contrast import samples as factory
    folder.mkdir(parents=True, exist_ok=True)
    m = e.model.model
    assert e.tokenizer.encode("zap", add_special_tokens=False) == [ZAP]
    assert e.tokenizer.encode("read", add_special_tokens=False) == [1055]
    assert m.num_visits == 48
    original = m._readout
    saved = []

    def hook(h, blocks):
        mixed = m.final_input(blocks, unit(h))[:, :, 0]
        saved[:] = [mixed]
        return original(h, blocks)

    object.__setattr__(m, "_readout", hook)
    try:
        for index in range(shards):
            path = folder / f"batch{index:03d}.npz"
            if path.exists() and path.with_suffix(".requests.npy").exists():
                with np.load(path) as d:
                    assert d["seed"] == seed
                continue
            begin = monotonic()
            values = []
            requests = []
            metadata = []
            for g, episode in enumerate(factory(e.tokenizer, index, seed)):
                from .requests import index as request_index

                requests.extend(request_index(e.tokenizer, episode))
                for feats, rows in replay(e, episode, index * 100 + g, saved):
                    values.append(feats)
                    metadata.extend(rows)
                print(
                    index, g, len(metadata), round(monotonic() - begin, 1), flush=True
                )
            columns = {
                k: np.array(v)
                for k, v in zip(
                    "position y offset kind domain pressure group token".split(),
                    zip(*metadata),
                )
            }
            ids, reqs = zip(*requests)
            np.testing.assert_array_equal(ids, columns["y"])
            np.save(path.with_suffix(".requests.npy"), np.asarray(reqs, dtype="i"))
            tmp = path.with_suffix(".tmp.npz")
            np.savez(tmp, x=np.concatenate(values), seed=seed, **columns)
            tmp.replace(path)
            print("saved", path, path.stat().st_size, flush=True)
    finally:
        object.__setattr__(m, "_readout", original)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=OUT / "features")
    p.add_argument("--shards", type=int, default=6)
    p.add_argument("--seed", type=int, default=993047)
    p.add_argument("--contrast", action="store_true")
    p.add_argument("--pin", action="store_true")
    p.add_argument("--evidence", action="store_true")
    args = p.parse_args()
    e = engine()
    with mx.stream(e.stream):
        collect(
            e, args.out, args.shards, args.seed, args.contrast, args.evidence, args.pin
        )

"""Low-rank residual from selected loop visits into Inkling's final depth mixture."""

import mlx.core as mx
import numpy as np
from zap.working_memory import occupancy

TAPS = [5, 17, 29, 41, 47, 48]


def unit(h):
    return mx.fast.rms_norm(h.astype(mx.float32), None, 1e-6)


def query_key(x, bank, w):
    if "query" in w:
        return unit(x @ w["query"]), unit(bank @ w["k"]), 4.0 / w["query"].shape[1]
    return x @ w["q"], bank @ w["k"], w["q"].shape[1] ** -0.5


def attend(x, bank, w, indices=None):
    """One extra attention head with the active user turn as its causal source."""
    q, k, scale = query_key(x, bank, w)
    v = bank @ w["v"]
    if indices is None:
        return mx.softmax((q @ k.T) * scale, axis=-1) @ v
    key = k[indices]
    value = v[indices]
    z = mx.sum(q[:, None, :] * key, axis=-1) * scale
    return mx.sum(
        mx.softmax(mx.where(indices == 0, -1e9, z), axis=-1)[:, :, None] * value, axis=1
    )


def modulation(x, pressure, w):
    z = x @ w["mod_in"]
    return (
        z * mx.sigmoid(z) * mx.tanh(pressure * w["mod_slope"] + w["mod_shift"])
    ) @ w["mod_out"]


def pointer(x, w):
    z = x @ w["pin_in"]
    return (z * mx.sigmoid(z)) @ w["pin_out"]


def residual(x, pressure, w, bank=None, indices=None, marker=1.0):
    z = x @ w["down"] + pressure * w["level"] + w["bias"]
    if bank is not None:
        z = z + attend(x, bank, w, indices)
    out = (z * mx.sigmoid(z)) @ w["up"]
    if "mod_in" in w:
        out = out + modulation(x, pressure, w) * (marker if "header" in w else 1.0)
    if "pin_in" in w:
        out = out + pointer(x, w)
    return out


def attach(e, path, gain=1.0):
    """Add no calls, forced tokens or interventions outside the residual stream."""
    model = e.model.model
    with np.load(path, allow_pickle=False) as f:
        taps = f["taps"].tolist()
        w = {k: mx.array(f[k]) for k in f.files if k != "taps"}
    assert (
        w["down"].shape == (len(taps) * 2304, w["up"].shape[0])
        and w["up"].shape[1] == 2304
    )
    assert set(taps) <= set(TAPS)
    if "forward" in e.model.__dict__:
        raise RuntimeError("Load the frozen base without a Zap head")
    if model._reference_visits:
        raise RuntimeError("Unexpected loopcd mode")
    original = type(model)
    generate = e.generate
    bank_tokens = None
    if "q" in w or "query" in w:
        from .requests import request

        def anchored(state, previous, anchor, *args, **kwargs):
            nonlocal bank_tokens
            ids = request(previous)
            with mx.stream(e.stream):
                bank_tokens = unit(model.embed(mx.array(ids, dtype=mx.uint32)))
            try:
                return generate(state, previous, anchor, *args, **kwargs)
            finally:
                bank_tokens = None

        e.generate = anchored

    class LoopReadout(original):
        def __call__(self, inputs, cache, input_embeddings, capture):
            bank = dict.fromkeys([*capture, *taps])
            object.__setattr__(self, "_adapter_visits", bank)
            object.__setattr__(
                self,
                "_adapter_marker",
                (inputs == 200001)[..., None] if "header" in w else 1.0,
            )
            try:
                result = super().__call__(inputs, cache, input_embeddings, bank)
                for key in capture:
                    capture[key] = bank[key]
                return result
            finally:
                object.__setattr__(self, "_adapter_visits", None)
                object.__setattr__(self, "_adapter_marker", None)

        def _readout(self, h, blocks):
            base = unit(self.final_input(blocks, unit(h))[:, :, 0])
            x = mx.concatenate(
                [base if k == 48 else unit(self._adapter_visits[k]) for k in taps],
                axis=-1,
            )
            p = min(2.0, occupancy.get()) - 1.0
            delta = residual(x, p, w, bank_tokens, marker=self._adapter_marker)
            return mx.fast.rms_norm(
                base + gain * delta, self.norm.weight.astype(mx.float32), self.norm.eps
            ).astype(h.dtype)

    object.__setattr__(model, "__class__", LoopReadout)

    def detach():
        object.__setattr__(model, "__class__", original)
        e.generate = generate

    return detach

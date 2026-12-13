"""A sparse learned residual for the Zap action, read from selected loop visits."""

from types import MethodType

import mlx.core as mx
import numpy as np

from .chat import MODEL
from .working_memory import occupancy


def install(model, tokenizer, path):
    (marker,) = tokenizer.encode(MODEL, add_special_tokens=False)
    (zap,) = tokenizer.encode("zap", add_special_tokens=False)
    with np.load(path, allow_pickle=False) as archive:
        visits = archive["visits"].tolist()
        w = archive["w"]
        center = archive.get("center")
        bias = archive["bias"].item() if center is None else 0
    width = len(visits) * model.args.text.hidden_size
    if (
        not visits
        or not set(visits) <= {17, 29, 41, 48}
        or w.shape != (width if center is None else 2 * width + 1,)
        or (
            center is not None
            and (center.shape != (width,) or not np.isfinite(center).all())
        )
        or not np.isfinite(w).all()
        or not np.isfinite(bias)
    ):
        raise ValueError("invalid loop readout for Inkling")
    weights = mx.array(w)
    if center is not None:
        center = mx.array(center)
    original = type(model).forward

    def forward(
        self,
        inputs,
        cache=None,
        input_embeddings=None,
        *,
        drafter=None,
        return_hidden=False,
        capture_layer_ids=None,
        **kwargs,
    ):
        # Request extra taps from the same forward. Hand only the original
        # requested features back to the speculative verifier and draft model.
        scope = getattr(drafter, "scope_uids", None)
        observe = (
            capture_layer_ids is None
            and not return_hidden
            and scope
            and inputs.shape == (len(scope), 1)
        )
        requested = list(
            drafter.target_layer_ids if observe else (capture_layer_ids or [])
        )
        output = original(
            self,
            inputs,
            cache,
            input_embeddings,
            drafter=drafter,
            capture_layer_ids=requested + visits,
            return_hidden=return_hidden,
            **kwargs,
        )
        start = len(requested)
        rows = []
        for state in output.hidden_states[start : start + len(visits)]:
            h = state.astype(mx.float32)
            rows.append(
                h * mx.rsqrt(mx.maximum(mx.mean(h * h, axis=-1, keepdims=True), 1e-10))
            )
        features = mx.concatenate(rows, axis=-1)
        if center is None:
            score = features @ weights + bias
        else:
            ratio = occupancy.get() - 1
            coeff = weights[:width] + ratio * weights[width:-1]
            score = (features - center) @ coeff + ratio * weights[-1]
        change = mx.where(
            inputs == marker, mx.clip(score, -4 if center is None else -16, 28), 0
        )
        output.logits = output.logits.at[..., zap].add(
            change.astype(output.logits.dtype)
        )
        del output.hidden_states[start : start + len(visits)]
        if observe:
            drafter.observe(scope, output.hidden_states)
        return output if return_hidden or capture_layer_ids else output.logits

    object.__setattr__(model, "forward", MethodType(forward, model))

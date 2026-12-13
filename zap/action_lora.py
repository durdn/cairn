"""Sparse output-head LoRA for the native Inkling target. Base weights stay frozen."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np


class ActionLoRA(nn.Module):
    def __init__(self, base, a, b, ids):
        super().__init__()
        self.base = base
        self.a = mx.array(a)
        self.b = mx.array(b)
        self.ids = mx.array(ids)

    def __call__(self, hidden):
        # Use the same native projection as the unwrapped head.
        from omlx.patches.inkling2.model import _linear

        logits = _linear(self.base, hidden)
        update = (hidden.astype(mx.float32) @ self.a) @ self.b
        return logits.at[..., self.ids].add(update.astype(logits.dtype))


def install(model, tokenizer, path):
    with np.load(path, allow_pickle=False) as archive:
        a, b = (archive[k].astype(np.float32) for k in ("a", "b"))
        ids = archive["ids"]
        names = archive["names"].tolist()
    if (
        names != ["zap", "read"]
        or ids.shape != (2,)
        or ids.dtype.kind not in "iu"
        or any(
            tokenizer.encode(name, add_special_tokens=False) != [int(i)]
            for name, i in zip(names, ids)
        )
        or a.ndim != 2
        or a.shape[0] != model.args.text.hidden_size
        or a.shape[1] < 1
        or b.shape != (a.shape[1], 2)
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
    ):
        raise ValueError("action LoRA does not match this Inkling checkpoint")
    model.lm_head = ActionLoRA(model.lm_head, a, b, ids)

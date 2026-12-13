"""Lossless native tensor pages for settled, single-row Inkling decode boundaries."""

import mlx.core as mx
import numpy as np
from omlx.patches.inkling2 import cache as windows
from .surgery import DraftHistory
from .ledger import Conflict


def freeze(engine, state, put, *, previous=None, unchanged=0, retain=None):
    def tensor(array, axis=0, old=None):
        if array is None:
            return None
        # A global KV page always spans the same token positions as the cache grows.
        # Hashing head-major flattened bytes directly would change all page boundaries.
        size = array.shape[axis]
        stride = max(1, 1048576 // max(1, array.nbytes // max(size, 1)))
        pages = []
        dtype = str(array.dtype).split(".")[-1]
        reuse = old is not None and old[0] == dtype and old[2:4] == [axis, stride]
        for page, start in enumerate(range(0, size, stride)):
            if reuse and start + stride <= unchanged and start + stride <= old[1][axis]:
                hexdigest = old[4][page]
                retain(hexdigest)
                pages.append(hexdigest)
                continue
            index = [slice(None)] * array.ndim
            index[axis] = slice(start, start + stride)
            raw = mx.contiguous(array[tuple(index)]).reshape(-1).view(mx.uint8)
            pages.append(put(np.asarray(raw).tobytes()))
        return [dtype, array.shape, axis, stride, pages]

    caches = []
    with mx.stream(engine.stream):
        for visit, (kv, ix) in enumerate(engine.layout):
            slot = state.cache[ix]
            if (
                slot.left_padding is not None
                or slot.lengths is not None
                or (kv is None and windows.tails(slot))
            ):
                raise Conflict("only a settled private row can be checkpointed")
            global_kv = None
            if kv is not None:
                entry = state.cache[kv]
                old = previous["caches"][visit][0] if previous else (None, None)
                global_kv = [
                    tensor(a[:, :, : entry.offset], 2, prior) if a is not None else None
                    for a, prior in zip((entry.keys, entry.values), old, strict=True)
                ]
            caches.append(
                [
                    global_kv,
                    [
                        tensor(
                            a, 2 if kv is None and i in (0, 1) and a is not None else 0
                        )
                        for i, a in enumerate(slot.cache)
                    ],
                ]
            )
        history = state.history
        return dict(
            caches=caches,
            length=engine.length(state.cache),
            draft=None if history is None else [history.end, tensor(history.rows, 1)],
        )


def thaw(engine, record, get, length):
    from .native import NativeState

    def tensor(spec):
        if spec is None:
            return None
        dtype, shape, axis, stride, digests = spec
        kind = getattr(mx, dtype)
        if not shape[axis]:
            return mx.zeros(shape, kind)
        pages = []
        for i, digest in enumerate(digests):
            part = list(shape)
            part[axis] = min(stride, shape[axis] - i * stride)
            pages.append(
                mx.array(np.frombuffer(get(digest), dtype=np.uint8))
                .view(kind)
                .reshape(part)
            )
        array = mx.concatenate(pages, axis=axis) if len(pages) > 1 else pages[0]
        if tuple(shape) != array.shape:
            raise Conflict("invalid tensor shape in Zap checkpoint")
        mx.eval(array)
        return array

    if record["length"] != length or len(record["caches"]) != len(engine.layout):
        raise Conflict("Zap checkpoint cache frontier disagrees with its token ledger")
    with mx.stream(engine.stream):
        cache = engine.model.make_cache()
        for (kv, ix), (global_kv, slots) in zip(
            engine.layout, record["caches"], strict=True
        ):
            if len(cache[ix].cache) != len(slots) or (kv is None) != (
                global_kv is None
            ):
                raise Conflict("incompatible Inkling checkpoint cache layout")
            if kv is not None:
                keys, values = map(tensor, global_kv)
                if length and (keys.shape[2] != length or keys.shape != values.shape):
                    raise Conflict("invalid global KV checkpoint")
                cache[kv].state = keys, values, length
            cache[ix].cache = [tensor(s) for s in slots]
        d = record["draft"]
        if d is not None and d[0] != length:
            raise Conflict("invalid draft frontier in Zap checkpoint")
        return NativeState(
            cache, None if d is None else DraftHistory(tensor(d[1]), d[0])
        )

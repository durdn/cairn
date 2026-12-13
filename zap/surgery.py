from dataclasses import dataclass
from time import perf_counter

import mlx.core as mx
from mlx_lm.models.cache import KVCache
from omlx.patches.inkling2 import cache as windows

from .ledger import Deletion


def select_rows(array, spans, axis):
    indices = mx.concatenate([mx.arange(a, b, dtype=mx.int32) for a, b in spans])
    return mx.take(array, indices, axis=axis)


@dataclass
class DraftHistory:
    rows: mx.array
    end: int

    @property
    def start(self):
        return self.end - self.rows.shape[1]

    def compact(self, deletion: Deletion):
        spans = deletion.in_suffix(self.start, self.end)
        # Only a suffix ending at the actual frontier can seed the next ring.
        end = self.start + (spans[-1][1] if spans else 0)
        if not spans or deletion.in_suffix(end):
            return None
        kept = select_rows(self.rows, spans, axis=1)
        mx.eval(kept)
        return DraftHistory(kept, deletion.remaining)


def stock_draft_history(drafter, row, end: int, project_context):
    if row.end != end:
        raise RuntimeError(f"DSpark capture frontier {row.end} differs from target {end}")
    # Pending rows are newer than the fed history. Bounded pending can have
    # skipped positions, so join only when the two segments abut.
    projected = row.restored
    if projected is None and row.history_end == row.fed and row.history:
        projected = mx.concatenate(row.history, axis=1)
    pending = row.pending
    if pending:
        from_pending = project_context(drafter.model, mx.concatenate(pending, axis=1))
        projected = (from_pending if projected is None
                     else mx.concatenate([projected, from_pending], axis=1))
    if projected is None:
        return None
    count = min(projected.shape[1], drafter.window - 1, end)
    if not count:
        return None
    rows = select_rows(projected, [(projected.shape[1] - count, projected.shape[1])], axis=1)
    mx.eval(rows)
    return DraftHistory(rows, end)


def compact_target(layout, old, candidate, deletion: Deletion, conv_width: int):
    start_time = perf_counter()
    n, new_n = deletion.length, deletion.remaining
    reset_conv = any(b > max(0, n - conv_width) for _, b in deletion.removed)
    before = after = missing = resets = 0
    for kv_slot, state_slot in layout:
        state, target = old[state_slot], candidate[state_slot]
        base = 0
        if kv_slot is None:
            base = windows.CONV
            if windows.tails(state) or state.left_padding is not None or state.lengths is not None:
                raise RuntimeError("sliding cache is not a settled single row")
            keys = state[windows.KEYS]
            if keys is None:
                missing += min(new_n, target.window - 1)
            else:
                pad = int(state[windows.PADDING].item())
                width = keys.shape[2] - pad
                if not 0 <= width <= n or keys.shape[0] != 1:
                    raise RuntimeError("invalid sliding cache width")
                origin = n - width
                spans = deletion.in_suffix(origin)
                available = sum(b - a for a, b in spans)
                # Preserve the native cache's extra rows for tile alignment.
                tile = 16
                reach = max(0, new_n - (target.window - 1)) // tile * tile
                skip = max(0, available - (new_n - reach))
                keep = []
                for a, b in spans:
                    take = min(skip, b - a)
                    skip -= take
                    if a + take < b:
                        keep.append((a + take + pad, b + pad))
                missing += max(0, min(new_n, target.window - 1) - available)
                if keep:
                    target[windows.KEYS] = select_rows(keys, keep, axis=2)
                    target[windows.VALUES] = select_rows(state[windows.VALUES], keep, axis=2)
                    target[windows.PADDING] = mx.zeros((1,), dtype=mx.int32)
        else:
            kv, replacement = old[kv_slot], candidate[kv_slot]
            if type(kv) is not KVCache or kv.offset != n or kv.keys.shape[0] != 1:
                raise RuntimeError("global cache is not a settled single row")
            before += kv.keys.nbytes + kv.values.nbytes
            if new_n:
                keys = select_rows(kv.keys, deletion.retained, axis=2)
                values = select_rows(kv.values, deletion.retained, axis=2)
                replacement.state = (keys, values, new_n)
                mx.eval(keys, values)
                after += keys.nbytes + values.nbytes
        for slot in range(base, base + 4):
            value = state[slot]
            if value is not None:
                target[slot] = mx.zeros_like(value) if reset_conv else value
                resets += int(reset_conv)
        mx.eval([value for value in target.cache if value is not None])
    return {
        "global_bytes_before": before, "global_bytes_after": after,
        "missing_local_rows": missing, "conv_resets": resets,
        "target_surgery_ms": (perf_counter() - start_time) * 1000,
    }

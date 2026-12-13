"""Prompt-conditioned retirement at completed jobs and during long tool loops."""

from collections import deque
from typing import NamedTuple

import numpy as np

from .targets import LABELS, TARGETS, prompt_label

WINDOW = 6


def prompt_embeddings(engine):
    import mlx.core as mx

    rows = []
    model = engine.model.model
    with mx.stream(engine.stream):
        for label in LABELS:
            ids = engine.tokenizer.encode("target length: " + label, add_special_tokens=False)
            embedded = model.embed_norm(model.embed(mx.array([ids], dtype=mx.uint32)))
            rows.append(embedded.astype(mx.float32).mean(axis=1).reshape(-1))
        value = mx.stack(rows)
        mx.eval(value)
    return np.array(value)


def telemetry(current, mean, last, prior):
    # Absolute length has the same scale for all prompts. Only the learned projection differs.
    return np.stack(
        np.broadcast_arrays(
            np.log2(np.maximum(current, 1) / 32768),
            np.log2(np.maximum(mean, 1) / 32768),
            (last - prior) / np.maximum(last, 1024),
            (current - last) / np.maximum(current, 1024),
        ),
        axis=-1,
    )


class Unit(NamedTuple):
    handle: str
    size: int
    scratch: bool
    age_id: int
    read: bool


def units(blocks, boundary, settled_reads=False):
    groups = {}
    last_answer = 0
    for block in blocks.values():
        if block.spans:
            groups.setdefault(block.group or block.id, []).append(block)
            if settled_reads and block.kind == "assistant_text":
                last_answer = int(block.id[1:])
    candidates = []
    for group in groups.values():
        kinds = {b.kind for b in group}
        read = kinds == {"tool_call", "tool_result"} and all(b.name == "read" and b.group for b in group)
        if any(b.protected for b in group):
            continue
        if group[0].group and "tool_call" in kinds and "tool_result" not in kinds:
            continue
        age_id = int(group[-1].id[1:])
        if age_id > boundary and not (read and age_id < last_answer):
            continue
        ids = [b.id for b in group]
        scratch = kinds <= {"reasoning", "manifest", "framing"}
        candidates.append(Unit(ids[0], sum(b.size for b in group), scratch, age_id, read))
    return candidates


def choose_units(candidates, budget, boundary, scratch_bonus, read_bonus=0, note_budget=float("inf")):
    # Whole tool groups are indivisible. The fitted bonus trades age against kind.
    ranked = sorted(
        candidates,
        key=lambda u: u.age_id / max(1, boundary) - scratch_bonus * u.scratch - read_bonus * u.read,
    )
    selected = []
    remaining = budget
    for handle, size, _, _, read in ranked:
        if remaining <= 0:
            break
        if size <= 2 * remaining and (read or size <= note_budget):
            selected.append(handle)
            remaining -= size
            if not read:
                note_budget -= size
    return selected


class LengthPolicy:
    def __init__(self, engine, filename, coordinate=True):
        self.coordinate = coordinate
        with np.load(filename, allow_pickle=False) as weights:
            projection = weights["projection"]
            bias = weights["bias"].item()
            self.gains = weights["gains"]
            self.priority = weights["priority"].item()
            self.read_bonus = weights["settled_read_bonus"].item() if "settled_read_bonus" in weights else 0.0
            self.note_reserve = weights["note_reserve"].item() if "note_reserve" in weights else 0.0
        embeddings = prompt_embeddings(engine)
        if projection.shape != embeddings.shape[1:] or self.gains.shape != (4,):
            raise ValueError("length head does not match this Inkling checkpoint")
        self.offsets = embeddings @ projection + bias
        if not np.isfinite(
            [*self.offsets, *self.gains, self.priority, self.read_bonus, self.note_reserve]
        ).all():
            raise ValueError("invalid length head")
        if not 0 <= self.note_reserve <= 1 or (self.note_reserve and sum(self.gains[:2]) <= 0):
            raise ValueError("invalid finished-read reserve")
        self.label = None
        self.history = deque(maxlen=WINDOW)
        self.boundary = 0

    def configure(self, messages, limit):
        self.label = prompt_label(messages)
        if self.target_tokens and self.target_tokens >= limit:
            raise ValueError("this target length needs a larger private --context-limit")

    @property
    def target_tokens(self):
        return TARGETS[LABELS.index(self.label)] if self.label else None

    @property
    def guidance(self):
        if not (self.label and self.coordinate and self.read_bonus):
            return ""
        return (
            "Manage your working memory as you work. When a long tool result has served its purpose, "
            "keep a brief working note with the fact or source path you still need, then call zap "
            "on the spent result before moving on. Decide this yourself during ordinary work. "
            "Use the actual result handles and batch finished results together. Keep short useful "
            "results and any source you still need to compare, quote, or cannot recover. "
            "The target length sets the size of your working memory. Automatic cleanup is a fallback."
        )

    def candidates(self, session, tool_boundary=None):
        if tool_boundary is not None:
            return units(session.blocks, tool_boundary)
        return units(session.blocks, self.boundary, settled_reads=self.read_bonus > 0)

    def retire(self, session, handles):
        session.zap(session.epoch, f"length-{session.epoch}", handles)

    def tool_step(self, session, prior_blocks):
        if self.target_tokens is None or len(session.tokens) <= self.target_tokens:
            return None
        return self.settle(session, tool_boundary=prior_blocks)

    def settle(self, session, *, tool_boundary=None):
        if self.label is None:
            return None
        current = len(session.tokens)
        last = self.history[-1] if self.history else current
        prior = self.history[-2] if len(self.history) >= 2 else last
        mean = np.mean(self.history) if self.history else current
        features = telemetry(current, mean, last, prior)
        fraction = float(np.clip(self.offsets[LABELS.index(self.label)] + self.gains @ features, 0, 0.60))
        candidates = self.candidates(session, tool_boundary)
        boundary = self.boundary if tool_boundary is None else tool_boundary
        note_budget = float("inf")
        if self.note_reserve and any(u.read and u.age_id > boundary for u in candidates):
            # At rest, current and mean coincide and the drift and arrival features are zero.
            # Solve the fitted head's zero-removal equation for its preferred resting length.
            equilibrium = 32768 * 2 ** (-self.offsets[LABELS.index(self.label)] / sum(self.gains[:2]))
            notes = current - sum(u.size for u in candidates if u.read)
            note_budget = max(0, notes - self.note_reserve * equilibrium)
        chosen = choose_units(
            candidates, current * fraction, boundary, self.priority, self.read_bonus, note_budget
        )
        fresh_reads = {u.handle for u in candidates if u.read and u.age_id > boundary}
        self.boundary = session.issued_blocks if tool_boundary is None else tool_boundary
        if chosen:
            self.retire(session, chosen)
        after = len(session.tokens)
        self.history.append(after)
        event = dict(
            target=self.label,
            trigger="answer" if tool_boundary is None else "tool_step",
            before=current,
            after=after,
            removed=current - after,
            fraction=fraction,
            groups=len(chosen),
            finished_reads=len(fresh_reads.intersection(chosen)),
            floor=current - sum(u.size for u in candidates),
        )
        session._event("length_control", session.epoch, **event)
        return event

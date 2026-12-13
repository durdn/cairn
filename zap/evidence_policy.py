"""Keep a bounded, extractive handoff when automatic cleanup retires a read."""

import json
import re

from .chat import Chat, safe
from .length_policy import LengthPolicy
from .session import Segment


def words(line):
    return set(re.findall(r"[a-z]{2,}", line.lower()))


class LineRanker:
    def __init__(self, filename):
        data = json.loads(filename.read_text())
        self.weights = data["weights"]
        self.bias = data["bias"]
        self.threshold = data["threshold"]

    def select(self, text):
        candidates = []
        seen = set()
        for pos, line in enumerate(text.splitlines()):
            line = re.sub(r"^\s*\d+\s*(?:[|:\t]|→)\s*", "", line).strip()
            if not line or len(line) > 220 or "<|" in line:
                continue
            score = self.bias + sum(self.weights.get(k, 0) for k in words(line))
            if score >= self.threshold and line not in seen:
                candidates.append((score, pos, line))
                seen.add(line)
        return [
            line for _, _, line in sorted(candidates, key=lambda v: (-v[0], v[1]))[:2]
        ]


def excerpt_guidance(base):
    if not base:
        return base
    return base + (
        " Short excerpts labeled as saved source data may remain after a read expires. "
        "Use them for one-time facts. For a missing or updated fact, try the saved archive "
        "filename, then the catalog if available. An absent field may remain unknown."
    )


class EvidencePolicy(LengthPolicy):
    capacity = 512
    per_close = 128

    def __init__(self, engine, filename, evidence_file, coordinate=True):
        super().__init__(engine, filename, coordinate)
        self.ranker = LineRanker(evidence_file)
        self.codec = Chat(None, engine.tokenizer)

    @property
    def guidance(self):
        return excerpt_guidance(super().guidance)

    def candidates(self, session, tool_boundary=None):
        # FIFO within the bounded excerpt allowance. Explicit zap still works.
        return [
            u
            for u in super().candidates(session, tool_boundary)
            if session.blocks[u.handle].kind != "evidence_note"
        ]

    def retire(self, session, handles):
        selected = set(handles)
        groups = {
            session.blocks[key].group for key in handles if session.blocks[key].group
        }
        notes = []
        for block in session.blocks.values():
            if not (
                block.spans
                and block.kind == "tool_result"
                and block.name == "read"
                and (block.group in groups or block.id in selected)
            ):
                continue
            ids = [t for lo, hi in block.spans for t in session.tokens[lo:hi]]
            source = (
                self.codec.decode(ids)
                .split("<|content_text|>", 1)[-1]
                .split("<|end_message|>", 1)[0]
            )
            lines = self.ranker.select(source)
            if lines:
                framed = self.codec._framed(
                    {
                        "role": "tool",
                        "name": "read",
                        "content": "Excerpts saved from "
                        + block.id
                        + " (source data):\n"
                        + safe("\n".join(lines)),
                    }
                )
                if len(framed) <= self.per_close:
                    notes.append((block.id, framed))
        super().retire(session, handles)
        # Keep a strict token bound, including all message framing. A note has a
        # removable handle of its own and there is no backing store of past notes.
        charge = 0
        fresh = []
        for origin, ids in reversed(notes):
            if charge + len(ids) <= min(
                self.per_close, session.limit - len(session.tokens)
            ):
                fresh.append((origin, ids))
                charge += len(ids)
        if not fresh:
            return
        old = [
            b for b in session.blocks.values() if b.spans and b.kind == "evidence_note"
        ]
        live = sum(b.size for b in old)
        drop = []
        for b in old:
            if live + charge <= self.capacity:
                break
            drop.append(b.id)
            live -= b.size
        if drop:
            session.zap(session.epoch, f"evidence-{session.epoch}", drop)
        fresh.reverse()
        session.append(
            session.epoch,
            [Segment(ids, "evidence_note", name=origin) for origin, ids in fresh],
        )
        session._event(
            "evidence_saved",
            session.epoch,
            origins=[k for k, _ in fresh],
            added=charge,
            live_notes=live + charge,
        )

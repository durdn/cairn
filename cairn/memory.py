"""Cairn's private, single-sequence block ledger. No model or GPU imports."""
from dataclasses import dataclass

TARGETS = {"low": 8192, "med": 32768, "high": 131072}


@dataclass(frozen=True)
class Block:
    id: str
    tokens: int
    protected: bool


class Ledger:
    """A block owns an entire exchange, including the reply and its delimiters.

    Only explicitly disposable exchanges (e.g. synthetic tickets) may go.
    The latest reply has a pending token, so its block is always protected.
    """

    def __init__(self, target, context, mode="model"):
        if (type(target) is not int or not 0 < target < context
                or mode not in ("model", "guided", "confirm", "silent", "fifo", "off")):
            raise ValueError("Invalid memory target, context or mode")
        self.target, self.context, self.mode = target, context, mode
        self.blocks = []
        self.pending = []
        self.pinned = set()
        self.note = ""
        self.receipt = ""
        self.retired = self.commits = self.serial = 0

    @property
    def live(self):
        return sum(b.tokens for b in self.blocks) - len(self.pending)

    @property
    def eligible(self):
        return {b.id for b in self.blocks[:-1] if not b.protected and b.id not in self.pinned}

    def pin_latest(self):
        """A host can protect a one-time source until its work closes."""
        if not self.blocks or self.blocks[-1].protected:
            raise ValueError("Only ticket sources can be pinned")
        handle = self.blocks[-1].id
        self.pinned.add(handle)
        return handle

    def unpin(self, handle):
        self.pinned.remove(handle)

    def describe(self):
        items = " ".join(f"{b.id}={b.tokens}" for b in self.blocks
                         if not b.protected and b.id not in self.pinned)
        return (f"Memory {self.live} tokens, target {self.target}, limit {self.context}. "
                f"Completed tickets available after this answer (tokens): {items or 'none'}.\n"
                f"Last receipt: {self.receipt or 'none'}\nNote: {self.note or 'none'}")

    def proposal(self, incoming):
        """Offer a cut for this turn. Never mutate the ledger on a proposal."""
        projected = self.live + incoming
        if projected <= self.target:
            return None, projected
        cut = None
        remaining = projected
        for block in self.blocks:
            if not block.protected and block.id not in self.pinned:
                remaining -= block.tokens
                cut = block.id
                if remaining <= self.target * 2 // 3:
                    break
        return cut, remaining

    def guidance(self, incoming):
        """Suggest a cut only. The model must still issue a valid tool call."""
        cut, remaining = self.proposal(incoming)
        summary = f"Active {self.live} plus {incoming} incoming, target {self.target}. Note: {self.note or 'none'}."
        if self.live + incoming <= self.target:
            return summary + " Room available. Return the answer."
        if not cut:
            return summary + " No eligible tickets."
        return (summary + f' Over budget. Include "zap":{{"through":"{cut}"}} in this answer '
                f'to release older tickets (about {remaining} left). Add keep or note inside zap if needed.')

    def record(self, tokens, pending, protected=True):
        if tokens <= len(pending) or tokens % 4 or tokens < 4:
            raise ValueError("Block must occupy whole pages with a committed anchor")
        self.serial += 1
        self.blocks.append(Block(f"b{self.serial:06d}", tokens, protected))
        self.pending = pending

    def _plan(self, args):
        if type(args) is not dict or not args or args.keys() - {"block_ids", "through", "keep", "note"}:
            raise ValueError("Unknown or empty Zap")
        eligible = self.eligible

        def ids(key):
            values = args.get(key, [])
            if (not isinstance(values, list) or not all(isinstance(v, str) and v in eligible for v in values)
                    or len(values) != len(set(values))):
                raise ValueError("Stale, protected or duplicate handle")
            return set(values)

        note = args.get("note", self.note)
        if not isinstance(note, str) or len(note) > 1200:
            raise ValueError("Note must be text of at most 1200 characters")
        if "through" in args:
            end = args["through"]
            if "block_ids" in args or not isinstance(end, str) or end not in eligible:
                raise ValueError("Invalid range")
            order = [b.id for b in self.blocks]
            drop = (set(order[:order.index(end)+1]) & eligible) - ids("keep")
        else:
            if "keep" in args:
                raise ValueError("Keep requires through")
            drop = ids("block_ids")
        if not drop and "note" not in args:
            raise ValueError("Nothing selected")
        kept, spans, at = [], [], 0
        for b in self.blocks:
            if b.id not in drop:
                kept.append(b)
            elif spans and spans[-1][1] == at:
                spans[-1] = (spans[-1][0], at + b.tokens)
            else:
                spans.append((at, at + b.tokens))
            at += b.tokens
        return kept, spans, note

    def zap(self, engine, args):
        if self.mode == "off":
            raise ValueError("Zap disabled")
        kept, spans, note = self._plan(args)
        removed = sum(end - start for start, end in spans)
        if spans:
            if self.live != engine.live:
                raise RuntimeError("Ledger diverged before edit")
            engine.zap(spans)
            if engine.live != self.live - removed:
                raise RuntimeError("Unverified edit, discard this session")
            self.commits += 1
        self.blocks, self.note = kept, note
        self.retired += removed
        self.receipt = f"Released {removed} tokens"
        return removed

    def reserve(self, engine, fresh, cap):
        """FIFO control has a 12.5% dead band. Model mode never auto-deletes."""
        need = self.live + fresh + cap
        if self.mode == "fifo" and (need > self.context or need > self.target + self.target // 8):
            eligible = self.eligible
            drop = []
            for block in self.blocks:
                if block.id in eligible:
                    need -= block.tokens
                    drop.append(block.id)
                    if need <= self.target:
                        break
            if need > self.context:
                raise OverflowError("Protected history exceeds available room")
            if drop:
                self.zap(engine, {"block_ids": drop})
        if need > self.context:
            raise OverflowError("No room for this turn and its output reservation")

    def backstop(self, engine):
        """Optional host authority over completed work, after the model's turn."""
        if self.mode != "confirm":
            raise ValueError("Backstop requires confirm mode")
        if self.live <= self.target * 5 // 4:
            return 0
        eligible, remaining = self.eligible, self.live
        drop = []
        for block in self.blocks:
            if block.id in eligible:
                drop.append(block.id)
                remaining -= block.tokens
                if remaining <= self.target * 2 // 3:
                    break
        return self.zap(engine, {"block_ids": drop}) if drop else 0

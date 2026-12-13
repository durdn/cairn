import json
from dataclasses import dataclass
from threading import RLock
from time import monotonic, time
from uuid import uuid4

from .ledger import Block, Conflict, plan
from .session_history import SessionHistory


@dataclass(frozen=True)
class Segment:
    tokens: list[int]
    kind: str
    protected: bool = False
    name: str = ""
    group: str = ""


class Lost(Conflict):
    pass


class Session:
    max_blocks = 8192
    max_operations = 8192

    def __init__(self, backend, trace, limit=65536, ttl=300, session_id=None):
        self.backend = backend
        self.trace = trace
        self.limit = limit
        self.ttl = ttl
        self.id = session_id or uuid4().hex
        self.lock = RLock()
        self.state = backend.empty()
        self.epoch = 0
        self.tokens = []
        self.retired_tokens = 0
        self.checkpoint_prefix = 0
        self.issued_blocks = 0
        self.spent_blocks = 0
        self.history = SessionHistory()
        self.blocks = {}
        self.retries = {}
        self.last_used = monotonic()
        self._event("start", self.epoch)

    def _event(self, kind, epoch, **data):
        if self.trace is None:
            return
        self.trace.write(json.dumps({"event": kind, "epoch": epoch, "session": self.id,
                                     "time": time(), **data}) + "\n")
        self.trace.flush()

    def check(self, epoch):
        if self.state is None or monotonic() - self.last_used >= self.ttl:
            self.close()
            raise Lost("private latent state was closed or expired")
        if type(epoch) is not int or self.epoch != epoch:
            raise Conflict(f"session epoch conflict (current {self.epoch})")
        self.last_used = monotonic()

    def close(self):
        with self.lock:
            self.state = None
            self.history.close()

    def block(self, key):
        with self.lock:
            return self.blocks.get(key) or self.history.block(key)

    def next_id(self, ahead=0):
        return f"b{self.issued_blocks + ahead + 1:04d}"

    def manifest(self, limit=8):
        live = [b for b in reversed(self.blocks.values()) if b.spans and not b.protected]
        return [{"id": b.id, "kind": b.kind, "name": b.name, "tokens": b.size}
                for b in live[:limit]]

    def _make_room(self, count):
        resident = len(self.blocks)
        if resident - self.spent_blocks + count > self.max_blocks:
            raise Conflict("private session block limit exceeded")
        if resident + count <= self.max_blocks and not (
            self.issued_blocks >= self.max_blocks and self.spent_blocks >= 256
        ):
            return
        spent = [block for block in self.blocks.values() if not block.spans]
        if spent:
            self.history.store_blocks(spent)
            for block in spent:
                del self.blocks[block.id]
            self.spent_blocks = 0

    def _append(self, segments, tokens, state, **metrics):
        if not segments or any(not part.tokens for part in segments):
            raise RuntimeError("empty committed token block")
        self._make_room(len(segments))
        count = len(self.tokens)
        recorded = []
        additions = {}
        for part in segments:
            key = self.next_id(len(additions))
            end = count + len(part.tokens)
            additions[key] = Block(key, part.kind, ((count, end),), part.name,
                                   part.group, part.protected)
            recorded.append({"id": key, "kind": part.kind, "name": part.name,
                             "range": [count, end], "group": part.group,
                             "original_token_ids": part.tokens})
            count = end
        if len(tokens) != count - len(self.tokens):
            raise RuntimeError("segment lengths disagree with native token count")
        self._event("append", self.epoch + 1, blocks=recorded, **metrics)
        self.tokens.extend(tokens)
        self.blocks.update(additions)
        self.issued_blocks += len(additions)
        self.state = state
        self.epoch += 1
        self.last_used = monotonic()

    def append(self, epoch, segments, cancelled=lambda: False):
        with self.lock:
            self.check(epoch)
            tokens = [token for part in segments for token in part.tokens]
            if not tokens:
                raise Conflict("an append requires at least one token")
            if len(self.tokens) + len(tokens) > self.limit:
                raise Conflict("private session context limit exceeded")
            self._make_room(len(segments))
            try:
                state = self.backend.prefill(self.state, tokens, cancelled)
                self._append(segments, tokens, state)
            except BaseException:
                self.close()
                raise

    def generate(self, epoch, inputs, max_tokens, split, *, temperature=0.0, top_p=1.0,
                 cancelled=lambda: False):
        with self.lock:
            self.check(epoch)
            new = [token for part in inputs for token in part.tokens]
            available = self.limit - len(self.tokens) - len(new)
            if not new or not 0 < max_tokens <= available:
                raise Conflict("generation requires a fresh input suffix within the context limit")
            self._make_room(len(inputs) + 1)
            try:
                previous = self.tokens + new[:-1]
                state = self.backend.prefill(self.state, new[:-1], cancelled)
                completion = self.backend.generate(
                    state, previous, new[-1], max_tokens, temperature, top_p, cancelled
                )
                generated = split(completion.tokens)
                observed = [token for part in generated for token in part.tokens]
                if observed != completion.tokens:
                    raise RuntimeError("assistant boundaries do not cover the emitted tokens")
                self._append(inputs + generated, new + observed, completion.state,
                             **completion.metrics)
                return completion
            except BaseException:
                self.close()
                raise

    def zap(self, epoch, operation, ids):
        with self.lock:
            if not isinstance(operation, str) or not 0 < len(operation) <= 128:
                raise Conflict("operation_id must contain 1 to 128 characters")
            if self.state is None or monotonic() - self.last_used >= self.ttl:
                self.close()
                raise Lost("private latent state was closed or expired")
            previous = self.retries.get(operation) or self.history.operation(operation)
            if previous is not None:
                requested, result = previous
                if requested != ids:
                    raise Conflict("operation ID was already used with different block IDs")
                return result
            self.check(epoch)
            deletion = plan(len(self.tokens), self.blocks, ids, archived=self.history.block)
            if len(self.retries) >= self.max_operations:
                self.history.store_operations(self.retries)
                self.retries.clear()
            result = {"zapped": list(deletion.selected),
                      "tokens_removed": deletion.length - deletion.remaining,
                      "active_tokens": deletion.remaining}
            if deletion.selected:
                result["epoch"] = self.epoch + 1
                state, metrics = self.backend.compact(self.state, deletion)
                kept = [token for a, b in deletion.retained for token in self.tokens[a:b]]
                self._event("zap", self.epoch + 1, **{
                    **{key: value for key, value in result.items() if key != "epoch"},
                    "operation_id": operation,
                    "block_types": [self.blocks[k].kind for k in deletion.selected],
                    "removed_ranges": deletion.removed, "retained_ranges": deletion.retained,
                    **metrics,
                })
                self.tokens, self.blocks, self.state = kept, deletion.blocks, state
                self.checkpoint_prefix = min(self.checkpoint_prefix, deletion.removed[0][0])
                self.retired_tokens += result["tokens_removed"]
                self.spent_blocks += len(deletion.selected)
                self.epoch += 1
            else:
                result["epoch"] = self.epoch
            self.retries[operation] = (list(ids), result)
            return result

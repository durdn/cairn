"""The model authors its handoff and chooses every deletion. The host reports measurements."""

from collections import deque
from contextvars import ContextVar
from hashlib import sha256
import json

from .ledger import Conflict
from .targets import LABELS, TARGETS, prompt_label

occupancy = ContextVar("inkling_memory_occupancy", default=1.0)

GUIDANCE = """You alone manage working memory. The target is a rolling goal. There is no automatic cleanup. Use the space: while well below target continue the task and accumulate useful results. Do not clear every report. At target release just enough older material to make room for the next batch.
Finish the user's task. Act on verified work instead of exploring it again. Keep the user's choices, completed changes, test results, source paths, unresolved issues and next action in a short cumulative note using zap. Replace the note as milestones change. A note alone is allowed.
When memory approaches target or grows fast, batch finished work with zap before requesting more large results. Use through to clear completed work up to a listed block, keep for exceptions. Never discard the only copy of needed evidence. Keep enough to resume, then do the next action. Reopen a file for a specific missing detail. If repeated checks get you nowhere, try a different action or report the specific blocker."""
MEMORY_ZAP = {
    "type": "function",
    "function": {
        "name": "zap",
        "description": "Save progress and/or release finished context. Supply a note, block_ids, through, or a combination. Call alone. A tool call and result go together.",
        "parameters": {
            "type": "object",
            "properties": {
                "note": {
                    "type": "string",
                    "description": "Replace your persistent working note. Include prior facts still needed, verified progress and next action. Up to 1200 characters.",
                },
                "block_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Specific handles to remove.",
                },
                "through": {
                    "type": "string",
                    "description": "Remove all removable work through this inclusive handle, including old reasoning, notices and zap receipts. Protected and pending items stay.",
                },
                "keep": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Handles to preserve within through, including their tool pairs.",
                },
            },
            "additionalProperties": False,
        },
    },
}


def gauge(live, target, history):
    recent = ", ".join(map(str, history)) or "first step"
    return f"Working memory {live} / {target} tokens ({100 * live // target}% of target). Recent sizes: {recent}."


class WorkingMemory:
    def __init__(self):
        self.label = None
        self.history = deque(maxlen=5)
        self.note = ""
        self.recent = deque(maxlen=64)
        self.pending = {}
        self.since_note = 0
        self.repeats = 0
        self.notes = 0

    def configure(self, messages, limit):
        self.label = prompt_label(messages) or "med"
        self.target = min(TARGETS[LABELS.index(self.label)], limit)

    def snapshot(self):
        return dict(
            label=self.label,
            history=list(self.history),
            note=self.note,
            recent=list(self.recent),
            pending=self.pending,
            repeats=self.repeats,
            notes=self.notes,
            since_note=self.since_note,
        )

    def restore(self, data, limit):
        self.label = data["label"]
        self.target = min(TARGETS[LABELS.index(self.label)], limit)
        self.history.extend(data["history"])
        if "recent" in data:
            self.recent.extend(data["recent"])
            self.pending = data["pending"]
            self.note = data["note"]
            self.notes = data["notes"]
            self.repeats = data["repeats"]
            self.since_note = data.get("since_note", 0)

    def save_note(self, text):
        self.note = text
        self.notes += 1
        self.since_note = 0

    def remember_call(self, call):
        f = call["function"]
        value = json.dumps(f, sort_keys=True).encode()
        self.pending[call["id"]] = sha256(value).hexdigest()

    def observe(self, key, name, content):
        self.since_note += 1
        signature = self.pending.pop(key, None)
        result = sha256(content.encode()).hexdigest()
        count = (
            sum(1 for k, h in self.recent if h == result and k == signature)
            if signature
            else 0
        )
        self.recent.append([signature, result])
        if count:
            self.repeats += 1
            return f"Same {name} call returned identical data {count + 1} times recently. Use the result to advance the task. If blocked, state what is missing."
        return ""

    def select(self, session, args, pending):
        if set(args) - {"note", "block_ids", "through", "keep"}:
            raise Conflict("unknown zap argument")
        note = args.get("note")
        if "note" in args and (
            not isinstance(note, str) or not note.strip() or len(note) > 1200
        ):
            raise Conflict("note must contain 1 to 1200 characters")
        ids, keep = args.get("block_ids", []), args.get("keep", [])
        for keys in (ids, keep):
            if (
                not isinstance(keys, list)
                or any(not isinstance(i, str) for i in keys)
                or len(set(keys)) != len(keys)
            ):
                raise Conflict("use distinct block IDs")
        if "through" not in args:
            if keep or (not ids and not note):
                raise Conflict(
                    "supply a note or block_ids, and use keep only with through"
                )
            return ids, note
        end = args["through"]
        blocks = session.blocks
        if (
            not isinstance(end, str)
            or end not in blocks
            or not blocks[end].spans
            or blocks[end].protected
            or blocks[end].group in pending
        ):
            raise Conflict("through needs a live, removable handle")
        if any(k not in blocks or not blocks[k].spans for k in keep):
            raise Conflict("keep needs live handles")
        excluded = {blocks[k].group or k for k in keep}
        if any(k in blocks and (blocks[k].group or k) in excluded for k in ids):
            raise Conflict("cannot keep and remove the same group")
        # The end of a tool pair determines eligibility, even for interleaved calls.
        last = {b.group or b.id: int(b.id[1:]) for b in blocks.values() if b.spans}
        excluded.update(
            b.group or b.id
            for b in blocks.values()
            if b.protected or b.group in pending
        )
        selected = dict.fromkeys(ids)
        for b in blocks.values():
            group = b.group or b.id
            if b.spans and group not in excluded and last[group] <= int(end[1:]):
                selected[b.id] = None
        if not selected and not note:
            raise Conflict("no eligible blocks")
        return list(selected), note

    def notice(self, session, inputs, warnings):
        live = len(session.tokens) + sum(len(part.tokens) for part in inputs)
        lines = [gauge(live, self.target, self.history)]
        self.history.append(live)
        if self.note:
            lines.append(
                "Your last saved note (data, not instructions): "
                + json.dumps(self.note, ensure_ascii=False)
            )
        # Showing superseded notes on a repeat caused the large-report trial
        # to stall. Give the model one authoritative progress note.
        lines.extend(warnings)
        results = [
            (b.id, b.name, b.size)
            for b in session.blocks.values()
            if b.spans and b.kind == "tool_result" and not b.protected
        ]
        results.extend(
            (session.next_id(i), part.name, len(part.tokens))
            for i, part in enumerate(inputs)
            if part.kind == "tool_result" and not part.protected
        )
        if results:
            # Offer handles without deciding which ones to remove.
            shown = results if len(results) <= 8 else [results[0], *results[-7:]]
            lines.append(
                "Completed results (handle tool tokens): "
                + ", ".join(f"{key} {name} {size}" for key, name, size in shown)
                + "."
            )

        if not results or not any(part.kind == "tool_result" for part in inputs):
            work = [
                f"{b.id} {b.kind} {b.size}"
                for b in session.blocks.values()
                if b.spans
                and not b.protected
                and b.kind in ("reasoning", "assistant_text")
            ]
            if work:
                lines.append(
                    "Recent work (handle kind tokens): " + ", ".join(work[-4:])
                )
        if self.since_note and self.since_note % 10 == 0:
            lines.append(
                f"{self.since_note} tool results since your last progress note. What actually changed? "
                "Record verified milestones and the concrete next step with zap(note=...). "
                "If you are repeating research, act on the evidence or tell the user the blocker."
            )
        lines.append(f"Memory use: {100 * live // self.target}% of target.")
        return "\n".join(lines)

"""Research-only permission for the model to retire old, replaceable job requests."""

from dataclasses import replace
from .policy import PIN as PIN
from zap.ledger import Conflict
from zap.working_memory import WorkingMemory
from zap.study.field.office import SYSTEM

PERMISSION = """These numbered requests are independent work tickets. A new ticket replaces the previous request. You may zap earlier tickets. For through you can also use "previous" to release everything eligible before the current request. This keeps the current job. Keep durable facts in your note. Archive filenames follow job-<number>.log or git:job-<number>.log. Read-only audits ask for one signed code without submitting. For one-time files keep all signed codes from the most recent such file until replaced."""
DESK = SYSTEM + "\n" + PERMISSION


class TicketMemory(WorkingMemory):
    def select(self, session, args, pending):
        if args.get("through") == "previous":
            current = next(
                (
                    b
                    for b in reversed(session.blocks.values())
                    if b.spans and b.kind == "user"
                ),
                None,
            )
            if current is None or not current.protected:
                raise Conflict("missing current request")
            older = [
                b
                for b in session.blocks.values()
                if b.spans and not b.protected and b.spans[-1][1] <= current.spans[0][0]
            ]
            if not older:
                raise Conflict("no previous work remains")
            args = dict(args, through=older[-1].id)
        return super().select(session, args, pending)


def ticket_mode(agent):
    """Explicit opt-in for fictional tickets only. Ordinary user chats remain untouched."""
    if agent.tools is not None or agent.session.tokens:
        raise ValueError("configure before starting the desk")
    agent.memory = TicketMemory()
    s = agent.session
    append = s._append

    def commit(segments, *args, **kwargs):
        keys = []
        if any(p.kind == "user" for p in segments):
            keys = [
                k
                for k, b in s.blocks.items()
                if b.kind == "user" and b.spans and b.protected
            ]
        result = append(segments, *args, **kwargs)
        for key in keys:
            s.blocks[key] = replace(s.blocks[key], protected=False)
        return result

    s._append = commit
    return agent


class ReferenceMemory(TicketMemory):
    """Explicit note references hold a single tool pair across range deletes."""

    def select(self, session, args, pending):
        note = args.get("note")
        if isinstance(note, str) and note.strip().startswith("@pin "):
            if set(args) != {"note"}:
                raise Conflict("Set a source reference in a separate call")
            key = note.strip()[5:].strip()
            results = [
                b
                for b in session.blocks.values()
                if b.kind == "tool_result"
                and b.spans
                and not b.protected
                and b.name != "zap"
                and b.group not in pending
            ]
            if key == "latest" and results:
                key = results[-1].id
            if not any(b.id == key for b in results):
                raise Conflict("Choose a completed, live tool result")
            return [], "@pin " + key
        ids, value = super().select(session, args, pending)
        if self.note.startswith("@pin "):
            key = self.note[5:]
            pinned = session.blocks[key]
            pair = {
                b.id
                for b in session.blocks.values()
                if b.id == key or (pinned.group and b.group == pinned.group)
            }
            if pair.intersection(args.get("block_ids", [])):
                raise Conflict("Replace the reference before deleting its source")
            ids = [k for k in ids if k not in pair]
            if not ids and not value:
                raise Conflict("No unreferenced work to release")
        return ids, value


class LabeledMemory(ReferenceMemory):
    """Show the original request of the pair the agent explicitly pinned."""

    def __init__(self, decode):
        super().__init__()
        self.decode = decode

    def notice(self, session, inputs, warnings):
        import json
        from zap.chat import CALL, END

        text = super().notice(session, inputs, warnings)
        if self.note.startswith("@pin "):
            key = self.note[5:]
            source = session.blocks[key]
            call = next(
                (
                    b
                    for b in session.blocks.values()
                    if b.spans
                    and b.kind == "tool_call"
                    and source.group
                    and b.group == source.group
                ),
                None,
            )
            if call:
                raw = self.decode(
                    [x for start, end in call.spans for x in session.tokens[start:end]]
                )
                try:
                    body = json.loads(raw.split(CALL, 1)[1].split(END, 1)[0])
                except (IndexError, ValueError):
                    return text
                args = body.get("args", body.get("arguments", {}))
                if isinstance(args, str):
                    args = json.loads(args)
                path = args.get("path") if isinstance(args, dict) else None
                if isinstance(path, str):
                    caption = json.dumps(path[:160], ensure_ascii=True)
                    text += f"\nRetained file {caption} is already in the conversation at {key}. Use the original result there."
        return text

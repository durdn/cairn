"""Opt-in, read-only memory advice for a live DSH dispatch receipt."""

from .core import Lab
from .daily_desk import COLUMN, FIELDS, SELECT, SYSTEM, TOOLS, chooser, last_ticket
from zap.chat import END, TEXT, safe
from zap.ledger import Conflict

SCHEMA = {
    "type": "function",
    "function": {
        "name": "desk_policy",
        "description": "Consult the dispatch desk's memory policy before releasing a receipt. Returns advice about whether to hold, clip, bookmark or release it. You carry out the chosen action.",
        "parameters": {
            "type": "object",
            "properties": {
                "block_id": {
                    "type": "string",
                    "description": "The live tool-result handle for this dispatch receipt.",
                },
                "ticket": {
                    "type": "string",
                    "description": "Copy the intake seal or plain-language work order.",
                },
                "previous_question": {
                    "type": "string",
                    "description": "The regular customer's most recent question, if known.",
                },
            },
            "required": ["block_id", "ticket"],
            "additionalProperties": False,
        },
    },
}


class DeskCoach:
    schema = SCHEMA

    def __init__(self, engine, heads):
        self.lab = Lab(engine)
        self.heads = heads
        if any(w["center"].size != engine.model.args.text.hidden_size for w in heads.values()):
            raise ValueError("dispatch policy width differs from the loaded Inkling model")

    def __call__(self, session, args):
        if not isinstance(args, dict) or set(args) - {"block_id", "ticket", "previous_question"}:
            raise Conflict("invalid desk_policy arguments")
        key = args.get("block_id")
        ticket = args.get("ticket")
        previous = args.get("previous_question", "")
        if (
            not isinstance(key, str)
            or not isinstance(ticket, str)
            or not 0 < len(ticket) <= 600
            or not isinstance(previous, str)
            or len(previous) > 400
        ):
            raise Conflict("supply a receipt handle, short ticket and optional previous question")
        block = session.block(key)
        if not block or block.kind != "tool_result" or block.name != "read" or not block.spans:
            raise Conflict("desk_policy needs a live read result")
        if block.size > 2048:
            raise Conflict("dispatch receipts may contain at most 2048 tokens")
        lab = self.lab
        if self.heads.get("tool", {}).get("focused"):
            from .focused_policy import select

            action, field = select(lab, safe(ticket), safe(previous), self.heads)
            result = {"advice": TOOLS[action]}
            if field is not None:
                result["column"] = FIELDS[field]
            session._event("desk_advice", session.epoch, block_id=key, **result)
            return result
        framed = lab.decode([t for a, b in block.spans for t in session.tokens[a:b]])
        _, marker, text = framed.partition(TEXT)
        if not marker:
            raise Conflict("could not read the text frame of this dispatch receipt")
        body = text.rsplit(END, 1)[0].removeprefix(f"[{key} tool_result read]\n")
        tape = lab.prime(
            lab.prefix(SYSTEM)
            + last_ticket(lab, safe(previous))
            + lab.message("user", safe(ticket))
            + lab.message("tool", safe(body), name="read")
        )
        action = chooser(lab, tape, SELECT, TOOLS, self.heads.get("tool"))
        result = {"advice": TOOLS[action]}
        if action == 2:
            result["column"] = FIELDS[chooser(lab, tape, COLUMN, FIELDS, self.heads.get("column"))]
        session._event("desk_advice", session.epoch, block_id=key, **result)
        return result

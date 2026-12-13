"""System prompt settings shared by model-managed memory and historical studies."""

import re

from .ledger import Conflict

LABELS = ("low", "med", "high")
TARGETS = (8192, 32768, 131072)
LINE = re.compile(r"^\s*target length\s*:\s*(low|med|medium|high)\s*$", re.I)


def prompt_label(messages):
    labels = set()
    for message in messages:
        if message["role"] != "system":
            break
        for line in message["content"].splitlines():
            match = LINE.fullmatch(line)
            if match:
                labels.add(match[1].lower().replace("medium", "med"))
    if len(labels) > 1:
        raise Conflict("conflicting system target length settings")
    return next(iter(labels), None)

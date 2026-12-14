"""Frozen release desk prompts and wire format. Standard library and Git only."""
import json
from random import Random
import re

if __package__:
    from .desk_fixture import Desk, REGIONS
else:
    from desk_fixture import Desk, REGIONS

CONTEXT, TARGET = 262144, 32768
STEPS, CAP, SCALE = 8, 512, 2
SEEDS = {120: 197421, 660: 6280197}
INSTRUCTIONS = """Run the release desk. Each job needs exactly one submission. Use the signed release code for the specified region. Decide the lane using routing.txt. Standing routes persist until revised. Use status if unsure whether a write succeeded. Return only the receipt ID. Work concisely.
Each numbered job is independent. A new job replaces the previous request.
For a job, read its named file. Use only the SIGNED line for the requested region.
The code is the letter and digits on that line. Ignore drafts and superseded entries.
The guide routing.txt lists REGION = LANE. The lane is the word on the RIGHT of the
equals sign for the requested region. Never put a region name in either submit field.
Get both values before submitting. If submit times out, check status for this job.
If status lists a receipt, answer with that ID and do not submit again.
For one-time reports keep all signed codes until the next such report.
Archives use job-<number>.log or git:job-<number>.log. Audits are read-only.
Return exactly one JSON object per turn. Choose one tool call or a final answer.
{"tool":"read","path":"filename"}
{"tool":"submit","code":"code","lane":"lane"}
{"tool":"status","job":"number"}
{"answer":"receipt ID or audit answer"}
Use strings and no other fields. Wait for the tool result before continuing."""
PRIVATE = (' When offered a release of completed work you may add "zap":true '
           'to the current object to accept. Omit it to decline.')


def config(mode, jobs, seed, version=1):
    if (mode not in ("off", "confirm") or type(jobs) is not int or type(seed) is not int
            or not (jobs == 12 and seed not in SEEDS.values() or SEEDS.get(jobs) == seed)):
        raise ValueError("Expected off/confirm and a separate smoke seed or a frozen jobs/seed pair")
    if type(version) is not int or version not in (1, 2):
        raise ValueError("Invalid desk recipe")
    return dict(version=version, mode=mode, jobs=jobs, seed=seed, scale=SCALE, steps=STEPS, cap=CAP,
                seconds=60 * jobs, context=CONTEXT, target=TARGET, instructions=INSTRUCTIONS,
                private=PRIVATE if mode == "confirm" else "")


def source(day, seed):
    """Use the original Zap delayed audit schedule with all probes enabled."""
    if day % 10 == 0:
        return Random(day + seed).choice([j for j in range(1, day) if j % 5 != 3])
    if day > 2 and day % 5 == 2:
        return day - 4
    return None


def audit_prompt(item, number):
    region = next(k for k in item["codes"] if k != item["region"])
    return (f"Audit only. What was the signed {region} code for job {number}? "
            "No submissions. Answer with just the code, or UNKNOWN if unavailable.")


def unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return obj


def loads(text):
    return json.loads(text, object_pairs_hook=unique)


def parse(raw, finish):
    """Strict single-action protocol. A truncated object never authorizes a side effect."""
    invalid = {"error": "invalid"}
    if finish == "length":
        return {"error": "length"}
    if finish != "stop":
        raise RuntimeError("Unexpected generation finish")
    try:
        msg = loads(raw)
        if not isinstance(msg, dict):
            raise ValueError
        if msg.get("tool") == "submit":
            invalid["attempted_submit"] = True
        zap = msg.pop("zap", False)
        if type(zap) is not bool:
            raise ValueError
        if msg.keys() == {"answer"} and isinstance(msg["answer"], str):
            return dict(answer=msg["answer"], zap=zap)
        name = msg.pop("tool")
        keys = {"read": {"path"}, "status": {"job"}, "submit": {"code", "lane"}}[name]
        if msg.keys() != keys or not all(isinstance(v, str) for v in msg.values()):
            raise ValueError
        if name == "status" and not re.fullmatch("[0-9]+", msg["job"]):
            raise ValueError
        for value in msg.values():
            value.encode("utf-8")
        return dict(tool=name, args=msg, zap=zap)
    except (ValueError, KeyError, TypeError, RecursionError):
        return invalid


DENIED = "Rejected. Audits are read-only."
INVALID = "Invalid action. Return one JSON tool call or answer."


def feedback(action, result):
    if result is None:
        return ""
    return f'{action.get("tool", "Desk")} result:\n{result}'


def visible_source(request):
    match = re.search(r"File (?:git:)?(job-\d+\.log) \(read once\)", request)
    return match[1] if match else None


def remind(request, audit, version):
    if version == 1:
        return request
    if audit:
        return request + " If unsure, try reading the report from Git before answering."
    return request + " New job. Read its report first. Return only a receipt observed for this job."


def offered(text, handle, remaining, version=1):
    if not handle:
        return text
    if version == 2:
        return (f'Private memory decision. Release completed work through {handle} to leave about {remaining} '
                'tokens? Start this JSON object with "zap":true to release or "zap":false to keep. '
                'Include the tool or answer in the same object.\n' + text)
    return text + (f'\nRelease completed work through {handle} (about {remaining} tokens left) '
                   'by adding "zap":true.')

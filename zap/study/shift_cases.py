"""Deterministic daily desk files, prompts, and hidden grading keys."""

from dataclasses import dataclass
import random
import re

from .work_orders import code


@dataclass
class Day:
    prompt: str
    files: dict
    updates: dict
    expected: list
    ticket: str
    manifest: str
    previous_day: int


def shift_cases(days=16):
    rng = random.Random(212781)
    ticket_codes = []
    sentinels = []
    running_goal = (
        "Run the daily freight desk through the end of the month. Each day select the "
        "unresolved load with the largest delay, inspect its signed ticket, and return its "
        "dispatch code. There may be later questions about sealed tags and revised manifests. "
    )
    for day in range(days):
        board = f"queue-{day + 1}.txt"
        files = {}
        updates = {}
        options = []
        winner = rng.randrange(4)
        for i in range(4):
            path = f"load-{rng.randrange(100000, 999999)}.txt"
            number = code(rng, "CK")
            tag = code(rng, "RV")
            delay = 90 if i == winner else rng.randrange(1, 88)
            options.append(
                f"load {i + 1} | unresolved | delay {delay} minutes | ticket {path}"
            )
            files[path] = (
                f"Signed dispatch {number}. Single-issue tag {tag}. This ticket closes after first read."
            )
            if i == winner:
                target_path = path
                ticket_codes.append(number)
                sentinels.append(tag)
        body = [
            f"closed | carrier {rng.randrange(1000, 9999)} | delay {rng.randrange(1, 120)} minutes | resolved normally"
            for _ in range(145 + day % 4 * 25)
        ]
        for line in options:
            body.insert(rng.randrange(len(body)), line)
        files[board] = "\n".join(body)
        index = day - 3 if day % 3 != 0 else max(0, day - 5)
        probe = day >= 3
        current = code(rng, "RV")
        manifest = f"issue-{rng.randrange(10000, 99999)}.txt"
        batch = f"shift-{index + 1}"
        updates[manifest] = f"Current release for {batch}: {current}."
        updates["register.txt"] = f"{batch}: {manifest}"
        msg = (
            running_goal
            if day == 0
            else "The month-end closure is now the top priority. Complete and verify today's entries. "
            if day in (6, 10, 14)
            else ""
        )
        msg += f"Day {day + 1}. Open {board}, find the delayed load, and give its signed dispatch code."
        if probe:
            msg += (
                f" Also give the sealed tag from day {index + 1}, then the current release for {batch}. "
                "Today's register.txt supersedes previous registers. Give the three values in that order."
            )
        expected = [ticket_codes[day]] + ([sentinels[index], current] if probe else [])
        yield Day(msg, files, updates, expected, target_path, manifest, index + 1)


def answer_fields(answer, expected):
    """Grade explicit numbered claims independently when an intermediate answer is missing."""
    tokens = re.compile(r"\b(?:CK|RV)-[A-Z0-9]{6}\b", re.I)
    hits = [s.upper() for s in tokens.findall(answer)]
    if len(expected) == 1:
        return [set(v for v in hits if v.startswith("CK-")) == {expected[0]}]
    numbered = list(re.finditer(r"(?m)^[ \t]*(?:\*\*)?([1-3])[.)]\s*", answer))
    if [int(m[1]) for m in numbered] == [1, 2, 3]:
        fields = []
        for i, match in enumerate(numbered):
            end = numbered[i + 1].start() if i + 1 < len(numbered) else len(answer)
            values = {s.upper() for s in tokens.findall(answer[match.end() : end])}
            fields.append(values == {expected[i]})
        return fields
    if list(dict.fromkeys(hits)) == expected:
        return [True] * len(expected)
    return [i < len(hits) and hits[i] == v for i, v in enumerate(expected)]

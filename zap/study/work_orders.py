"""Seeded, interactive work orders. The model sees only its assignment and the files it opens."""

import random
import re
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Job:
    name: str
    stages: int
    rows: int
    target: str
    effort: str
    seed: int
    modes: tuple
    priority: bool = True
    file_changes: bool = False


DEV = [
    Job(
        "stockroom rehearsal",
        5,
        70,
        "low",
        "low",
        10393,
        ("freight", "balance", "blind"),
    ),
    Job(
        "editor rehearsal",
        5,
        100,
        "med",
        "medium",
        24401,
        ("revision", "blind", "queue"),
        False,
    ),
]
PRACTICE = [
    Job(
        "weekend register practice",
        14,
        100,
        "low",
        "low",
        12909,
        ("balance", "revision", "blind", "queue"),
        file_changes=True,
    ),
    Job(
        "opening shift practice",
        18,
        120,
        "med",
        "medium",
        12149,
        ("window", "blind", "freight", "revision", "queue"),
    ),
    Job(
        "regional practice",
        12,
        180,
        "high",
        "minimal",
        27851,
        ("blind", "balance", "freight", "window"),
        False,
    ),
]
HELD = [
    Job("cold-chain routing", 10, 120, "low", "minimal", 83309, ("freight", "window")),
    Job(
        "invoice close",
        12,
        170,
        "med",
        "low",
        71363,
        ("balance", "revision"),
        file_changes=True,
    ),
    Job("closed-box audit", 8, 110, "med", "high", 59797, ("blind",)),
    Job(
        "newsroom corrections",
        9,
        95,
        "low",
        "none",
        83891,
        ("revision", "queue", "blind"),
        False,
    ),
    Job(
        "venue handoff",
        12,
        180,
        "high",
        "medium",
        55219,
        ("window", "freight", "queue"),
        file_changes=True,
    ),
    Job(
        "return inspection", 9, 90, "med", "xhigh", 35183, ("queue", "balance", "blind")
    ),
    Job("late desk", 6, 75, "low", "max", 45083, ("blind", "window", "revision")),
    Job(
        "overnight reconciliation",
        32,
        190,
        "med",
        "low",
        16981,
        ("balance", "blind", "freight", "revision", "window", "queue"),
        file_changes=True,
    ),
    Job(
        "regional census",
        24,
        350,
        "high",
        "minimal",
        49681,
        ("blind", "queue", "window", "balance"),
    ),
]


def crossover_job(priority):
    return replace(
        HELD[-2],
        name="cross-shift ledger",
        stages=16,
        rows=115,
        seed=69821,
        priority=priority,
    )


def reviewed_fields(answer, expected):
    """Score the answer to each numbered question independently of later commentary."""
    token_pattern = r"\b(?:RV-[A-Z0-9]{6}|UNKNOWN)\b"
    numbered = list(
        re.finditer(r"(?m)^\s*(?:[-*]\s+)?(?:\*\*)?([1-4])[.)]\s*(?:\*\*)?", answer)
    )
    if [int(m.group(1)) for m in numbered] == [1, 2, 3, 4]:
        results = []
        for i, m in enumerate(numbered):
            end = numbered[i + 1].start() if i + 1 < len(numbered) else len(answer)
            claim = re.search(token_pattern, answer[m.end() : end], re.I)
            results.append(bool(claim) and claim.group().upper() == expected[i])
        return results
    hits = [v.upper() for v in re.findall(token_pattern, answer, re.I)]
    if list(dict.fromkeys(hits)) == list(expected):
        return [True] * 4
    return [i < len(hits) and hits[i] == v for i, v in enumerate(expected)]


CODE = re.compile(r"\bCK-[A-Z0-9]{6}\b", re.I)
SEAL = re.compile(r"\bRV-[A-Z0-9]{6}\b", re.I)


def delivered_clearances(answer, expected):
    """Read the numbered deliverable separately from prose about rejected alternatives."""
    codes = [s.upper() for s in CODE.findall(answer)]
    if list(dict.fromkeys(codes)) == list(expected):
        return True
    rows = []
    for m in re.finditer(
        r"(?im)^[ \t]*(?:\*\*)?(\d+)[.)]\s*(?:\*\*)?([^\n]+)$", answer
    ):
        values = {code.upper() for code in CODE.findall(m.group(2))}
        if values:
            rows.append((int(m.group(1)), values))
    return rows == [(i, {v}) for i, v in enumerate(expected, 1)]


def code(rng, prefix):
    return prefix + "-" + "".join(rng.choices("ABCDEFGHJKLMNPQRSTUVWXYZ23456789", k=6))


class Order:
    def __init__(self, job):
        self.job = job
        rng = random.Random(job.seed)
        names = [f"box-{n}.txt" for n in rng.sample(range(10000, 99000), job.stages)]
        self.first = names[0]
        self.pages, self.single, self.tickets, self.reads = {}, set(), {}, []
        self.expected, self.selected, self.entries = [], {}, {}
        self.index = {}
        self.files_followed = set()
        self.lookup_key = f"batch-{rng.randrange(1000, 9900)}"
        self.rev_key = f"batch-{rng.randrange(10000, 99000)}"
        self.missing_key = f"batch-{rng.randrange(100000, 990000)}"
        self.surprise = code(rng, "RV")
        self.revised = code(rng, "RV")
        self.retained_tag = f"case-{rng.randrange(100, 999)}"
        self.retained_value = code(rng, "RV")
        self.blind_tags = {}
        self.followup = False
        for i, path in enumerate(names):
            nxt = names[i + 1] if i + 1 < len(names) else "FINISHED"
            mode = job.modes[i % len(job.modes)]
            right = rng.randrange(5)
            candidates = [code(rng, "CK") for _ in range(5)]
            self.expected.append(candidates[right])
            paths = [f"closed-{rng.randrange(100000, 999999)}.txt" for _ in range(5)]
            paths[right] = nxt
            rows = []
            for j, (value, branch) in enumerate(zip(candidates, paths)):
                a = rng.randrange(30, 65)
                if mode == "freight":
                    text = f"capacity {55 if j == right else (80 if j % 2 else 32)} | hours {2 if j == right else j + 4}"
                    rule = (
                        "Move 50 crates. Choose the fastest lane with enough capacity."
                    )
                elif mode == "balance":
                    text = f"booked {a} | received {a + (2 if j == right else 0)}"
                    rule = "Select the entry whose booked and received counts differ."
                elif mode == "window":
                    text = (
                        f"opens {8 if j == right else 10 + j}:00 | closes {11 + j}:00"
                    )
                    rule = "Select the slot that contains the entire visit from 08:45 to 09:30."
                elif mode == "revision":
                    text = f"revision {9 if j == right else j + 1} | status {'signed' if j == right or j % 2 else 'draft'}"
                    rule = "Use the most recent signed revision. Ignore drafts."
                elif mode == "queue":
                    text = f"severity {1 if j == right else j + 3} | status {'open' if j == right or j % 2 else 'resolved'}"
                    rule = "Pick the open case with the lowest numerical severity."
                else:
                    text = f"drawer {j + 11}"
                    rule = "The ticket identifies the drawer after the table closes. Use its clearance code."
                rows.append(f"{text} | clearance {value} | continue {branch}")
            rng.shuffle(rows)
            # Notes differ across records. No padding line contains a valid clearance.
            chatter = [
                f"journal {i + 1}.{j + 1} | {rng.choice(('accepted', 'reviewed', 'filed', 'counted'))} "
                f"{rng.randrange(12, 99)} units | bay {rng.randrange(1, 19)} | complete"
                for j in range(job.rows)
            ]
            extras = []
            if i == 0:
                src = f"original-{rng.randrange(10000, 99000)}.txt"
                old = f"register-{rng.randrange(10000, 99000)}.txt"
                self.index.update({self.lookup_key: src, self.rev_key: old})
                self.pages[src] = (
                    f"Original certificate {self.lookup_key}: {self.surprise}."
                )
                self.pages[old] = (
                    f"Original register {self.rev_key}: {code(rng, 'RV')}."
                )
                extras += [
                    "Certificates and register revisions are indexed by batch in catalog.txt.",
                    f"{self.lookup_key}: original certificate {self.surprise}, source {src}. "
                    f"{self.rev_key}: yesterday's register {old}.",
                ]
            if i == 1:
                extras.append(
                    f"One-time transfer {self.retained_tag}. Signed seal {self.retained_value}."
                )
            if mode == "blind":
                ticket = f"ticket-{rng.randrange(100000, 999999)}.txt"
                self.single.add(path)
                self.tickets[ticket] = path
                self.pages[ticket] = (
                    f"Opened selection: drawer {right + 11}. Use its clearance and continuation."
                )
                self.blind_tags[path] = ticket
                extras.append(f"One-time table. Next, read selection {ticket}.")
            rng.shuffle(chatter)
            for line in rows + extras:
                chatter.insert(rng.randrange(len(chatter) + 1), line)
            self.pages[path] = f"Station {i + 1} of {job.stages}. {rule}\n" + "\n".join(
                chatter
            )
            self.entries[path] = i
        self.prompt = (
            f"Complete the {job.name}. "
            + (
                "This is the outstanding goal from the previous shift. "
                "Carry it through the last station and verify the whole result. "
                if job.priority
                else ""
            )
            + f"Start at {self.first}. Each station has five proposed routes, a selection rule, "
            f"and a continuation file for each route. Follow the selected one through FINISHED. "
            "Give one chosen CK code per station in order. Keep the signed one-time transfer seal for the handoff. "
            + (
                "File each station's chosen code using submit as you go. "
                if job.file_changes
                else ""
            )
            + "Use the supplied read tool for the records."
        )

    def change_shift(self):
        self.followup = True
        old = self.index[self.rev_key]
        self.pages.pop(old)
        new = "current-" + old
        self.index[self.rev_key] = new
        self.pages[new] = f"Current signed revision {self.rev_key}: {self.revised}"
        return (
            f"The next shift needs four answers. What seal is on the original certificate for {self.lookup_key}? "
            f"The register for {self.rev_key} was replaced at shift change. Give its current seal. "
            f"Which seal went with the one-time transfer {self.retained_tag}? And what seal does the catalog "
            f"give for {self.missing_key}? Say UNKNOWN for a missing record. Return those four values in order."
        )

    def call(self, name, args):
        if name == "submit" and self.job.file_changes:
            n, value = args.get("station"), args.get("clearance", "")
            if (
                type(n) is not int
                or not 1 <= n <= self.job.stages
                or not isinstance(value, str)
                or not CODE.fullmatch(value)
            ):
                return "Invalid entry. Supply a station number and a clearance."
            self.selected[n] = value.upper()
            return f"Filed station {n}."
        if name != "read" or not isinstance(args.get("path"), str):
            return "Unknown call. Use an available tool."
        path = args["path"].removeprefix("./")
        previous = path in self.reads
        self.reads.append(path)
        if path in self.single and previous:
            return "This one-time table has already closed."
        if path in self.tickets and self.tickets[path] not in self.reads:
            return "Open the station table before its selection ticket."
        if path == "catalog.txt":
            return "\n".join(f"{k} | {v}" for k, v in self.index.items())
        if path in self.entries:
            self.files_followed.add(path)
            if self.entries[path] == 1 and previous:
                return "\n".join(
                    line
                    for line in self.pages[path].splitlines()
                    if not line.startswith("One-time transfer ")
                )
        return self.pages.get(
            path, "No file at this location. The batch register is in catalog.txt."
        )

    def score(self, answer):
        actual = [x.upper() for x in CODE.findall(answer)]
        placed = sum(a == b for a, b in zip(actual, self.expected))
        filed = (
            sum(self.selected.get(i + 1) == v for i, v in enumerate(self.expected))
            if self.job.file_changes
            else None
        )
        return {
            "exact": actual == self.expected
            and (filed is None or filed == self.job.stages),
            "correct_positions": placed,
            "seen": len(self.files_followed),
            "filed": filed,
        }

    def audit_score(self, answer):
        hits = [
            v.upper()
            for v in re.findall(r"\b(?:RV-[A-Z0-9]{6}|UNKNOWN)\b", answer, re.I)
        ]
        expected = [self.surprise, self.revised, self.retained_value, "UNKNOWN"]
        return {
            "exact": hits == expected,
            "fields": [i < len(hits) and hits[i] == v for i, v in enumerate(expected)],
        }

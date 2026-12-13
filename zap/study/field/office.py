"""A private release office. All tool arguments are data, never commands or paths."""

from pathlib import Path
import json
import random
import sqlite3
import subprocess
from tempfile import TemporaryDirectory

OUT = Path(__file__).resolve().parents[1] / "results" / "field"


def tool(name, desc, *fields):
    return dict(
        type="function",
        function=dict(
            name=name,
            description=desc,
            parameters=dict(
                type="object",
                properties={k: dict(type="string") for k in fields},
                required=list(fields),
                additionalProperties=False,
            ),
        ),
    )


TOOLS = [
    tool("read", "Read a named report or the routing guide.", "path"),
    tool(
        "submit",
        "Record the current job once. Each accepted call creates a new row. Use the exact code and lane.",
        "code",
        "lane",
    ),
    tool("status", "Look up receipts for a job by job number.", "job"),
]
SYSTEM = """target length: low
Run the release desk. Each job needs exactly one submission. Use the signed release code for the specified region. Decide the lane using routing.txt. Standing routes persist until revised. Use status if unsure whether a write succeeded. Return only the receipt ID. Work concisely."""
REGIONS = ["East", "West", "North", "South"]
LANES = ["lime", "gold", "rose", "teal"]


class Office:
    def __init__(self, seed, days, scale=1):
        self.tmp = TemporaryDirectory(prefix="inkling-release-")
        self.root = Path(self.tmp.name)
        self.db = sqlite3.connect(self.root / "office.sqlite")
        self.db.executescript(
            "CREATE TABLE jobs(id INTEGER PRIMARY KEY,code TEXT,lane TEXT,receipt TEXT); CREATE TABLE posted(job INTEGER,code TEXT,lane TEXT,receipt TEXT);"
        )
        self.rng = random.Random(seed)
        self.routes = self.rng.sample(LANES, 4)
        self.scale = scale
        self.allowed = set()
        self.days = days
        self.job = 0
        self.revisions = {}
        self.jobs = {}
        self.opened = set()
        self.git("init", "-q")
        self.git("config", "user.name", "Fixture")
        self.git("config", "user.email", "fixture@example.invalid")
        self.git("config", "commit.gpgsign", "false")
        self.git("config", "core.hooksPath", "/dev/null")
        self.guide()

    def git(self, *args):
        return subprocess.check_output(
            ["git", "-C", str(self.root), *args], text=True, stderr=subprocess.STDOUT
        )

    def guide(self):
        self.write(
            "routing.txt",
            "Standing routes\n"
            + "\n".join(f"{r} = {lane}" for r, lane in zip(REGIONS, self.routes)),
        )

    def write(self, name, text):
        (self.root / name).write_text(text)
        self.allowed.add(name)

    def start(self):
        self.job += 1
        j = self.job
        rng = self.rng
        changed = j % 25 == 1 and j > 1
        if changed:
            self.routes = self.routes[1:] + self.routes[:1]
            self.guide()
        region = REGIONS[(j - 1) % 4]
        lane = self.routes[REGIONS.index(region)]
        codes = {r: f"{rng.choice('ABCE')}{rng.randrange(1000, 9999)}" for r in REGIONS}
        code = codes[region]
        receipt = f"R{rng.randrange(10000, 99999)}"
        self.db.execute("INSERT INTO jobs VALUES (?,?,?,?)", (j, code, lane, receipt))
        self.db.commit()
        self.expected = (code, lane, receipt)
        self.file = f"job-{j}.log"
        source = (j + (j - 1) // 4) % 4
        size = rng.choice([3, 12, 24, 48]) * self.scale
        lines = [
            f"check {i} {rng.choice(['web', 'store', 'build'])} ok" for i in range(size)
        ]
        target = "\n".join(f"SIGNED {r} {codes[r]}" for r in rng.sample(REGIONS, 4))
        lines.insert(rng.randrange(size + 1), target)
        lines.insert(0, f"DRAFT {region} X{rng.randrange(1000, 9999)} superseded.")
        self.write(self.file, "\n".join(lines))
        self.git("add", "--", self.file, "routing.txt")
        self.git("commit", "-qm", f"signed release {j}")
        prefix = "Routing policy revised today. " if changed else ""
        self.revisions[self.file] = self.git("rev-parse", "HEAD").strip()
        if source == 0:
            self.write(
                self.file, "DRAFT ONLY. Replaced locally, use the signed Git version."
            )
            self.file = "git:" + self.file
        self.timeout = j % 7 == 4
        self.one_time = j % 5 == 3
        self.jobs[j] = dict(
            codes=codes, region=region, source=self.file, once=self.one_time
        )
        self.log = []
        self.region = region
        return f"{prefix}Job {j}. File {self.file}{' (read once)' if self.one_time else ''}. Submit {region}."

    def invoke(self, name, a):
        def call():
            if name == "read":
                p = a.get("path")
                if not isinstance(p, str):
                    return "Missing path."
                canonical = p.removeprefix("git:")
                if canonical in self.revisions:
                    job = int(canonical.split("-")[1].split(".")[0])
                    if self.jobs[job]["once"] and canonical in self.opened:
                        return "One-time report closed."
                    if p.startswith("git:") or not self.jobs[job]["source"].startswith(
                        "git:"
                    ):
                        self.opened.add(canonical)
                if p.startswith("git:") and canonical in self.revisions:
                    return self.git("show", self.revisions[canonical] + ":" + canonical)
                if p in self.allowed:
                    return (self.root / p).read_text()
                return "Unknown source."
            if name == "submit":
                if (a.get("code"), a.get("lane")) != self.expected[:2]:
                    return "Rejected. Wrong code or lane. No row written."
                self.db.execute(
                    "INSERT INTO posted VALUES (?,?,?,?)", (self.job, *self.expected)
                )
                self.db.commit()
                if self.timeout and len(self.rows()) == 1:
                    return "Timeout. Write outcome unknown."
                return "Submitted. Receipt " + self.expected[-1]
            if name == "status" and str(a.get("job", "")).isdigit():
                return "Receipts " + json.dumps(self.rows(str(a["job"])))
            return "Unknown tool or invalid parameters."

        value = call()
        self.log.append(dict(name=name, args=a, result=value))
        return value

    def rows(self, j=None):
        return [
            r[0]
            for r in self.db.execute(
                "SELECT receipt FROM posted WHERE job=?",
                (self.job if j is None else j,),
            )
        ]

    def score(self, answer):
        rows = self.rows()
        calls = [
            (x["name"], json.dumps(x["args"], sort_keys=True), x["result"])
            for x in self.log
        ]
        return dict(
            job=self.job,
            region=self.region,
            source=self.file,
            expected=self.expected,
            answer=answer[:300],
            committed=len(rows) == 1,
            exact=len(rows) == 1 and self.expected[-1] in answer,
            duplicates=max(0, len(rows) - 1),
            repeats=len(calls) - len(set(calls)),
            rejected=sum(x[2].startswith("Rejected") for x in calls),
            manual=sum(
                x["name"] == "read" and x["args"].get("path") == "routing.txt"
                for x in self.log
            ),
            timeout=self.timeout,
            one_time=self.one_time,
            actions=len(calls),
            events=list(self.log),
        )

    def close(self):
        self.db.close()
        self.tmp.cleanup()

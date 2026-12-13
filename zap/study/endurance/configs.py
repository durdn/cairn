"""Transfer to a changing config file, a new tool and a verification step."""

import argparse
import hashlib
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from zap.study.field.office import tool

TOOLS = [
    tool("read", "Read a build log or the current pins.json by filename.", "path"),
    tool(
        "pin",
        "Update pins.json. Set one component to the given build number. Returns the result of the write.",
        "component",
        "build",
    ),
]
POLICY = """target length: low
Maintain pins.json. Each ticket replaces the previous request. You may Zap previous tickets using through previous. For each change, open the named log and use the stable build of the requested component. Ignore candidate builds. Pin exactly once, then read pins.json to verify it. Reply with the build number alone. For a lookup, use the named archive without changing pins. All logs remain available."""
NAMES = "beacon atlas search sync export calendar inbox parser maps editor storage charts audit fonts widgets".split()


class Repo:
    def __init__(self, path, seed):
        self.path = path / "pins.json"
        self.path.write_text(json.dumps(dict.fromkeys(NAMES, "0"), indent=2))
        self.rng = Random(seed)
        self.files = {}
        self.builds = {}
        self.used = {}
        self.issued = 0

    def start(self, i, lookup):
        r = self.rng
        if lookup:
            j = r.randint(1, i - 2)
            component = r.choice([x for x in NAMES if x != self.used[j]])
            prompt = f"Lookup only. In archived build-{j}.txt what was the stable build for {component}? No changes."
        else:
            j = i
            names = r.sample(NAMES, len(NAMES))
            component = r.choice(names)
            self.used[j] = component
            values = r.sample(range(10000, 99999), len(names) * 2)
            self.builds[j] = dict(zip(names, values))
            lines = [
                f"{k}  candidate {v}  stable {self.builds[j][k]}"
                for k, v in zip(names, values[len(names) :])
            ]
            for test_number in range(r.randint(16, 92)):
                lines.insert(
                    r.randint(0, len(lines)),
                    f"test {test_number} {r.choice(names)} passed",
                )
            self.files[f"build-{j}.txt"] = "\n".join(lines)
            prompt = f"Change {i}. Use build-{j}.txt to pin {component} to its stable build. Check the file after the update."
        self.before = json.loads(self.path.read_text())
        self.writes = []
        self.checked = False
        self.expected = str(self.builds[j][component])
        self.component = component
        self.lookup = lookup
        return dict(
            day=i,
            lookup=lookup,
            source=j,
            prompt=prompt,
            expected=self.expected,
            component=component,
        )

    def invoke(self, name, args):
        if name == "read":
            key = args.get("path")
            if key == "pins.json":
                self.checked = bool(self.writes)
                return self.path.read_text()
            if isinstance(key, str):
                return self.files.get(key, "Unknown file.")
        if name == "pin":
            component = args.get("component")
            build = args.get("build")
            if (
                isinstance(component, str)
                and component in NAMES
                and isinstance(build, str)
                and build.isdecimal()
                and len(build) == 5
            ):
                state = json.loads(self.path.read_text())
                state[component] = build
                self.path.write_text(json.dumps(state, indent=2))
                self.checked = False
                self.writes.append((component, build))
                self.issued += 1
                return (
                    "Update acknowledged."
                    if self.issued % 7
                    else "Response lost. Check pins.json."
                )
        return "Invalid request."

    def score(self, answer, finish):
        after = json.loads(self.path.read_text())
        want = dict(self.before)
        if not self.lookup:
            want[self.component] = self.expected
        valid = after == want and len(self.writes) == int(not self.lookup)
        return dict(
            exact=valid
            and (self.checked or self.lookup)
            and finish == "stop"
            and answer == self.expected,
            verified=self.checked,
            writes=len(self.writes),
            correct_file=valid,
        )


def schedule(repo, n):
    for i in range(1, n + 1):
        yield repo.start(i, False)
        if i % 5 == 0:
            yield repo.start(i, True)


def run(a):
    from .trial import arm, current

    cfg = dict(
        days=a.days,
        seed=a.seed,
        weights=hashlib.sha256(a.weights.read_bytes()).hexdigest()
        if a.weights
        else "installed",
        policy=POLICY,
        output=a.output,
    )
    agent = current(arm(a.weights, 1.0))
    try:
        with TemporaryDirectory() as d, a.out.with_suffix(".jsonl").open("x") as stream:
            a.out.with_suffix(".json").write_text(json.dumps(cfg, indent=2))
            repo = Repo(Path(d), a.seed)
            pending = [dict(role="system", content=POLICY)]
            for row in schedule(repo, a.days):
                pending.append(dict(role="user", content=row["prompt"]))
                actions = []
                previous = agent.session.retired_tokens
                total = 0
                for _ in range(7):
                    agent.trace = []
                    msg, finish, usage = agent.complete(
                        pending,
                        TOOLS,
                        "none",
                        a.output,
                        0.0,
                        1.0,
                        lambda: False,
                        suffix=True,
                    )
                    total += usage["completion_tokens"]
                    actions.extend(agent.trace)
                    pending = []
                    for call in msg.get("tool_calls", []):
                        f = call["function"]
                        args = json.loads(f["arguments"])
                        result = repo.invoke(f["name"], args)
                        actions.append(
                            dict(
                                name=f["name"],
                                args=args,
                                sha=hashlib.sha256(result.encode()).hexdigest(),
                            )
                        )
                        pending.append(
                            dict(role="tool", tool_call_id=call["id"], content=result)
                        )
                    if not pending:
                        break
                answer = msg.get("content", "").strip()
                if pending:
                    finish = "limit"
                assert agent.session.retired_tokens == agent.model_zap_tokens
                row.update(
                    repo.score(answer, finish),
                    answer=answer[:200],
                    finish=finish,
                    events=actions,
                    live=len(agent.session.tokens),
                    freed=agent.session.retired_tokens - previous,
                    output=total,
                )
                print(json.dumps(row), file=stream, flush=True)
                print(
                    row["day"],
                    "lookup" if row["lookup"] else "update",
                    row["exact"],
                    row["correct_file"],
                    row["live"],
                    row["freed"],
                    total,
                    flush=True,
                )
    finally:
        agent.session.close()


def verify_configs(path):
    cfg = json.loads(path.with_suffix(".json").read_text())
    assert cfg["policy"] == POLICY
    rows = [json.loads(x) for x in path.with_suffix(".jsonl").read_text().splitlines()]
    with TemporaryDirectory() as d:
        repo = Repo(Path(d), cfg["seed"])
        stream = iter(rows)
        for job in schedule(repo, cfg["days"]):
            r = next(stream)
            assert all(r[k] == v for k, v in job.items())
            for e in r["events"]:
                if "sha" in e:
                    result = repo.invoke(e["name"], e["args"])
                    assert e["sha"] == hashlib.sha256(result.encode()).hexdigest()
            assert all(
                r[k] == v for k, v in repo.score(r["answer"], r["finish"]).items()
            )
            assert r["freed"] == sum(e.get("removed", 0) for e in r["events"])
        assert next(stream, None) is None
    jobs = [r for r in rows if not r["lookup"]]
    follow = [r for r in rows if r["lookup"]]
    stats = dict(
        updates=[sum(r["exact"] for r in jobs), len(jobs)],
        files=[sum(r["correct_file"] for r in jobs), len(jobs)],
        lookup=[sum(r["exact"] for r in follow), len(follow)],
        extra=sum(max(0, r["writes"] - int(not r["lookup"])) for r in rows),
        peak=max(r["live"] for r in rows),
        removed=sum(r["freed"] for r in rows),
        limits=sum(r["finish"] in ("length", "limit") for r in rows),
    )
    path.with_suffix(".scores.json").write_text(json.dumps(stats, indent=2))
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--seed", type=int, default=388713)
    p.add_argument("--days", type=int, default=30)
    p.add_argument("--output", type=int, default=512)
    a = p.parse_args()
    run(a)
    print(verify_configs(a.out))

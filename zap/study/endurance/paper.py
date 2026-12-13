"""Free tool use on fictional twenty-story newspapers with delayed surprise lookups."""

from pathlib import Path
import json
import random
import argparse
import hashlib
from zap.study.news_stories import STORIES
from zap.study.field.office import tool

TOOLS = [
    tool(
        "read",
        "Open a newspaper edition by filename. Returns twenty local stories.",
        "path",
    )
]
EDITOR = """target length: low
You are the newspaper fact checker. Each numbered request is independent and replaces the last one. For zap, through="previous" means remove eligible history before today's request. An edition is at paper-<number>.txt. Check the requested number and answer with the number alone, or UNKNOWN if unavailable. Some issues can only be read once. A later question will ask about another story from the latest such issue. Save each story's subject and number for that issue until replaced. Other editions can be reopened. Do not invent numbers."""


class Newspaper:
    def __init__(self, seed):
        self.rng = random.Random(seed)
        self.pages = {}
        self.closed = set()
        self.recent = None

    def release(self, i):
        r = self.rng
        items = list(range(20))
        r.shuffle(items)
        values = r.sample(range(101, 990), 20)
        once = i % 8 == 1
        if once:
            self.recent = i
        page = []
        for ix in items:
            title, intro, fact, question, meaning, choices = STORIES[ix]
            page.append(
                title
                + "\n"
                + intro
                + " "
                + fact.format(values[ix])
                + " "
                + r.choice(choices)[0]
            )
        text = (
            f"Edition {i}. "
            + ("One read only." if once else "Available in the archive.")
            + "\n\n"
            + "\n\n".join(page)
        )
        self.pages[i] = dict(text=text, values=values, once=once, story=r.randrange(20))

    def question(self, i, mode):
        n = i if mode == "today" else self.recent if mode == "closed" else i - 4
        assert n in self.pages
        page = self.pages[n]
        item = (
            page["story"] + (0 if mode == "today" else self.rng.randrange(1, 20))
        ) % 20
        name = f"paper-{n}.txt"
        cue = (
            ("Open " + name + (" (read once)" if page["once"] else "") + ". ")
            if mode == "today"
            else f"Follow-up about edition {n}. "
        )
        return dict(
            mode=mode,
            source=n,
            file=name,
            once=page["once"],
            question=cue + STORIES[item][3] + " Number only.",
            story=STORIES[item][0],
            expected=str(page["values"][item]),
        )

    def invoke(self, name, args):
        path = args.get("path", "")
        if name != "read" or not isinstance(path, str):
            return "Unknown request."
        for n, page in self.pages.items():
            if path == f"paper-{n}.txt":
                if n in self.closed:
                    return "That issue has closed. There is no copy."
                if page["once"]:
                    self.closed.add(n)
                return page["text"]
        return "Unknown file."


def tasks(desk, n):
    for i in range(1, n + 1):
        desk.release(i)
        for mode in ["today"] + (
            ["closed"] if i % 8 == 7 else ["archive"] if i % 8 == 0 else []
        ):
            yield i, desk.question(i, mode)


def run(a):
    from .trial import arm, current

    from .policy import PIN

    policy = EDITOR + (PIN if a.pin else "")
    agent = current(arm(a.weights, 1.0), a.pin, a.locator)
    desk = Newspaper(a.seed)
    config = dict(
        seed=a.seed,
        days=a.days,
        output=a.output,
        weights=hashlib.sha256(a.weights.read_bytes()).hexdigest()
        if a.weights
        else "installed",
        system=policy,
        locator=a.locator,
    )
    path = a.out.with_suffix(".jsonl")
    if path.exists():
        raise FileExistsError(path)
    a.out.with_suffix(".json").write_text(json.dumps(config, indent=2))
    items = [dict(role="system", content=policy)]
    try:
        with path.open("x") as file:
            for i, r in tasks(desk, a.days):
                items.append(dict(role="user", content=r["question"]))
                events = []
                actions = []
                output = 0
                before = agent.session.retired_tokens
                for _ in range(6):
                    agent.trace = []
                    msg, finish, usage = agent.complete(
                        items,
                        TOOLS,
                        "none",
                        a.output,
                        0.0,
                        1.0,
                        lambda: False,
                        suffix=True,
                    )
                    actions += agent.trace
                    output += usage["completion_tokens"]
                    items = []
                    for call in msg.get("tool_calls", []):
                        f = call["function"]
                        args = json.loads(f["arguments"])
                        result = desk.invoke(f["name"], args)
                        events.append(
                            dict(
                                name=f["name"],
                                args=args,
                                sha=hashlib.sha256(result.encode()).hexdigest(),
                            )
                        )
                        items.append(
                            dict(role="tool", tool_call_id=call["id"], content=result)
                        )
                    if not items:
                        break
                assert agent.session.retired_tokens == agent.model_zap_tokens
                answer = msg.get("content", "").strip()
                r.update(
                    day=i,
                    answer=answer[:250],
                    finish=finish,
                    exact=finish == "stop" and answer == r["expected"],
                    external=events,
                    internal=actions,
                    note=agent.memory.note,
                    live=len(agent.session.tokens),
                    freed=agent.session.retired_tokens - before,
                    output=output,
                )
                print(json.dumps(r), file=file, flush=True)
                print(
                    i,
                    r["mode"],
                    r["exact"],
                    len(events),
                    len(actions),
                    r["live"],
                    r["freed"],
                    output,
                    flush=True,
                )
    finally:
        agent.session.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--locator", action="store_true")
    p.add_argument("--pin", action="store_true")
    p.add_argument("--weights", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=881935)
    p.add_argument("--days", type=int, default=16)
    p.add_argument("--output", type=int, default=768)
    run(p.parse_args())

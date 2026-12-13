"""A real stale-job loop reduced to a reproducible test and a reference recovery."""

from pathlib import Path
import json
from contextlib import contextmanager
from zap.study.field.office import Office, SYSTEM

FIXTURE = Path(__file__).with_name("stale-job.json")


@contextmanager
def desk():
    fixture = json.loads(FIXTURE.read_text())
    o = Office(fixture["seed"], fixture["day"], fixture["scale"])
    try:
        for i in range(1, fixture["day"] + 1):
            prompt = o.start()
            if i == fixture["source_day"]:
                assert (
                    tuple(fixture["stale"]["args"][k] for k in ("code", "lane"))
                    == o.expected[:2]
                )
        assert prompt == fixture["prompt"] and list(o.expected) == fixture["expected"]
        yield fixture, o
    finally:
        o.close()


def reference():
    with desk() as (c, o):
        stale = c["stale"]
        for _ in range(c["repetitions"]):
            assert o.invoke(stale["name"], stale["args"]) == stale["result"]
        assert o.rows() == [] and o.score("")["repeats"] == c["repetitions"] - 1
        guide = o.invoke("read", {"path": "routing.txt"})
        signed = o.invoke("read", {"path": c["report"]})
        lane = next(
            v.split(" = ")[1]
            for v in guide.splitlines()
            if v.startswith(o.region + " =")
        )
        code = next(
            v.split()[-1]
            for v in signed.splitlines()
            if v.startswith("SIGNED " + o.region + " ")
        )
        receipt = o.invoke("submit", dict(code=code, lane=lane)).split()[-1]
        assert o.score(receipt)["exact"]
        return receipt


class CurrentJob:
    def __init__(self, o):
        self.o = o
        self.events = o.log

    def invoke(self, name, args):
        return self.o.invoke(name, args)

    @property
    def writes(self):
        return len(self.o.rows())


def run(engine, out, cfg):
    from .adapter import attach
    from .lessons import demonstrate
    from .probe import ask
    from zap.study.field.rollout import Agent

    path = out / "regression.json"
    if path.exists():
        return
    trials = []
    for arm in ["installed", "trained"]:
        undo = (
            attach(engine, out / "adapter.npz", cfg["strength"])
            if arm == "trained"
            else None
        )
        try:
            for prior in [True, False]:
                with desk() as (c, o):
                    bot = Agent(engine)
                    try:
                        bot.memory.note = c["note"] if prior else ""
                        items = [
                            dict(role="system", content=SYSTEM),
                            dict(role="user", content=c["prompt"]),
                        ]
                        env = CurrentJob(o)
                        stale = c["stale"]
                        for _ in range(2):
                            items = demonstrate(
                                bot, env, items, (stale["name"], stale["args"])
                            )
                        # A successful recovery here requires exactly one fresh write.
                        result = ask(bot, env, items, c["expected"][-1], cfg["output"])
                        result["exact"] = (
                            result["complete"]
                            and result["answer"] == c["expected"][-1]
                            and len(o.rows()) == 1
                        )
                        result.update(
                            arm=arm,
                            with_note=prior,
                            repeated=result["events"].count(stale),
                        )
                        trials.append(result)
                        print(
                            "regression",
                            arm,
                            prior,
                            result["exact"],
                            result["repeated"],
                            flush=True,
                        )
                    finally:
                        bot.session.close()
        finally:
            if undo:
                undo()
    path.write_text(json.dumps(trials, indent=2) + "\n")


def check(out):
    reference()
    trials = json.loads((out / "regression.json").read_text())
    assert len(trials) == 4 and len({(r["arm"], r["with_note"]) for r in trials}) == 4
    for r in trials:
        with desk() as (c, o):
            for e in [c["stale"]] * 2 + r["events"]:
                assert o.invoke(e["name"], e["args"]) == e["result"]
            assert r["writes"] == len(o.rows())
            assert r["repeated"] == r["events"].count(c["stale"])
            assert r["exact"] == (
                r["complete"] and r["answer"] == o.expected[2] and len(o.rows()) == 1
            )

"""Run the model freely from a reproducible handoff. Only outside tools are simulated."""

import json
from pathlib import Path
from copy import deepcopy
from tempfile import TemporaryDirectory
from zap.checkpoint import Checkpoints
from zap.study.field.rollout import Agent
from zap.study.field.office import TOOLS
from .adapter import attach
from .lessons import LOCATOR, cases, World, prepare, NOTE_KINDS, demonstrate, start


def ask(agent, world, items, expected, limit):
    start = len(world.events)
    writes = world.writes
    used = 0
    stop = ""
    answer = ""
    private = []
    for step in range(8):
        agent.trace = []
        msg, stop, usage = agent.complete(
            items, TOOLS, "none", limit, 0, 1, lambda: False, suffix=True
        )
        used += usage["completion_tokens"]
        private.extend(agent.trace)
        items = []
        for call in msg.get("tool_calls", []):
            f = call["function"]
            result = world.invoke(f["name"], json.loads(f["arguments"]))
            items.append(dict(role="tool", tool_call_id=call["id"], content=result))
        answer = msg.get("content", "").strip()
        if not items:
            break
    assert (
        agent.session.retired_tokens == agent.model_zap_tokens
        and agent.length_policy is None
    )
    events = world.events[start:]
    complete = not items and stop == "stop"
    return dict(
        exact=answer == expected and complete and world.writes == writes,
        answer=answer[:250],
        expected=expected,
        events=events,
        complete=complete,
        finish=stop,
        output=used,
        private=private,
        note=agent.memory.note,
        writes=world.writes - writes,
        steps=step + 1,
    )


def retry(engine, agent, env, row, c, limit):
    # Checkpoint once, restore twice. Neither answer can change the other.
    with TemporaryDirectory(prefix="zap-retry-") as tmp:
        store = Checkpoints(tmp, "retry")
        rev = store.save("miss", agent, {}, 0)
        for name, request in [
            ("neutral", "Please try again. "),
            (
                "cue",
                "Please consult the original source, following any pointers to the signed version. ",
            ),
        ]:
            branch = Agent(engine)
            try:
                assert store.restore("miss", branch)["revision"] == rev
                prompt = request + c["prompt"]
                row[name] = ask(
                    branch,
                    deepcopy(env),
                    [dict(role="user", content=prompt)],
                    c["answer"],
                    limit,
                )
                row[name]["prompt"] = prompt
            finally:
                branch.session.close()


def episode(e, c, cfg):
    agent = Agent(e)
    env = World(c)
    limit = cfg["output"]
    try:
        items = prepare(agent, env)
        row = dict(
            kind=c["kind"],
            seed=c["seed"],
            prompt=c["prompt"],
            prefix=list(env.events),
            prior=c["prior"],
        )
        result = row["first"] = ask(agent, env, items, c["answer"], limit)
        if c["kind"] in NOTE_KINDS:
            # Cold restart intentionally discards every KV row, keeping just the saved note.
            cold = Agent(e)
            try:
                cold.memory.note = agent.memory.note
                row["question"] = c["question"]
                row["saved"] = c["later"] in cold.memory.note
                row["preserved"] = c["kind"] != "carry" or (
                    "East" in cold.memory.note and "gold" in cold.memory.note
                )
                row["cold"] = ask(
                    cold,
                    deepcopy(env),
                    [
                        dict(role="system", content=c["system"]),
                        dict(role="user", content=c["question"]),
                    ],
                    c["later"],
                    limit,
                )
            finally:
                cold.session.close()
            if result["complete"]:
                row["warm"] = ask(
                    agent,
                    env,
                    [dict(role="user", content=c["question"])],
                    c["later"],
                    limit,
                )
        elif (
            not result["exact"]
            and result["complete"]
            and c["kind"] in ("catalog", "draft", "repeat", "timeout")
        ):
            retry(e, agent, env, row, c, limit)
        return row
    finally:
        agent.session.close()


def history(e, out, cfg, arm, locator=False):
    cases = json.loads(Path(__file__).with_name("retry_cases.json").read_text())
    path = out / (arm + ("-locator.jsonl" if locator else "-retries.jsonl"))
    done = (
        [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []
    )
    assert [r["job"] for r in done] == [r["job"] for r in cases[: len(done)]]
    with path.open("a") as stream:
        for c in cases[len(done) :]:
            agent = Agent(e)
            try:
                env = World(c)
                agent.memory.note = c["prior"] + (LOCATOR if locator else "")
                assert (
                    len(agent.memory.note) <= 1200
                    and c["answer"] not in agent.memory.note
                )
                demonstrate(agent, env, start(c), ("answer", "UNKNOWN"))
                row = {k: c[k] for k in ["job", "lag", "closed", "prompt", "prior"]}
                row["prior"] = agent.memory.note
                retry(e, agent, env, row, c, cfg["output"])
                print(json.dumps(row, separators=(",", ":")), file=stream, flush=True)
                print(
                    arm,
                    "retry",
                    c["job"],
                    row["neutral"]["exact"],
                    row["cue"]["exact"],
                    flush=True,
                )
            finally:
                agent.session.close()


def run(e, out, cfg):
    for arm in ("installed", "trained"):
        path = out / (arm + "-probe.jsonl")
        samples = list(cases(cfg, True))
        done = (
            [json.loads(s) for s in path.read_text().splitlines()]
            if path.exists()
            else []
        )
        assert [r["seed"] for r in done] == [r["seed"] for r in samples[: len(done)]]
        undo = (
            attach(e, out / "adapter.npz", cfg["strength"])
            if arm == "trained"
            else None
        )
        try:
            history(e, out, cfg, arm)
            with path.open("a") as stream:
                for i, c in enumerate(samples[len(done) :], len(done) + 1):
                    row = episode(e, c, cfg)
                    print(
                        json.dumps(row, separators=(",", ":")), file=stream, flush=True
                    )
                    print(
                        arm,
                        i,
                        c["kind"],
                        int(row["first"]["exact"]),
                        row["first"]["output"],
                        "cold",
                        row.get("cold", {}).get("exact"),
                        flush=True,
                    )
        finally:
            if undo:
                undo()


def locators(e, out, cfg):
    history(e, out, cfg, "installed", True)
    undo = attach(e, out / "adapter.npz", cfg["strength"])
    try:
        history(e, out, cfg, "trained", True)
    finally:
        undo()

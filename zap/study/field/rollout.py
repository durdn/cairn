"""Run real, free-form Inkling tool turns and branch one decision at a saved boundary."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import mlx.core as mx
import numpy as np

from zap.chat import Chat, MODEL, THINK
from zap.checkpoint import Checkpoints
from zap.session import Session
from zap.service import local_loader
from zap.study.core import RUNTIME
from zap.working_memory import occupancy
from .office import OUT, TOOLS, Office, SYSTEM

WEB = OUT.parent / "autonomy" / "memory-head.npz"
VISITS = [29, 41]
TOKEN_LIMIT = 460


class Agent(Chat):
    def __init__(self, engine):
        super().__init__(
            Session(engine, None, limit=180224, ttl=7200),
            engine.tokenizer,
            autonomous=True,
        )
        self.trace = []

    def _model_zap(self, call, calls, internal_names):
        event = dict(name="zap", args=call["function"]["arguments"], removed=0)
        self.trace.append(event)
        reply = super()._model_zap(call, calls, internal_names)
        event["removed"] = reply["tokens_removed"]
        event["saved"] = "saved_note" in reply
        return reply


class Decision:
    """Record the original pre-action prefix, change just the first tool token on the replay."""

    def __init__(self, engine, agent):
        self.engine = engine
        self.marker = agent.markers[MODEL]
        self.think = agent.markers[THINK]
        (self.zap,) = agent.encode("zap")
        self.prefix = None
        self.recent = list(agent.memory.history)
        self.feature = None
        self.slot = None
        self.meta = {}

    def run(self, fn, replay=False):
        e = self.engine
        generate = e.generate

        def controlled(state, previous, anchor, maximum, *args, **kw):
            e.generate = generate
            if not replay:
                result = generate(state, previous, anchor, maximum, *args, **kw)
                ids = result.tokens
                p = next(
                    (
                        i
                        for i in range(len(ids) - 1)
                        if ids[i] == self.marker and ids[i + 1] != self.think
                    ),
                    None,
                )
                if p is not None and p + 3 < maximum and p < 500:
                    self.prefix = ids[: p + 1]
                    self.slot = ids[p + 1]
                    self.previous = previous
                    self.anchor = anchor
                return result
            assert previous == self.previous and anchor == self.anchor
            # Capture from the true restored cache, including survival of earlier zaps.
            # Use the identical prefill path to seed DSpark as for ordinary decoding.
            update = e._capture

            def capture(cache, uid, tokens):
                with mx.stream(e.stream):
                    layers = dict.fromkeys([*e.drafter.target_layer_ids, *VISITS])
                    h = e.model.model(
                        mx.array([tokens], dtype=mx.uint32), cache, None, layers
                    )
                    e.drafter.seed(uid, [layers[k] for k in e.drafter.target_layer_ids])
                    x = mx.stack([layers[k][0, -1].astype(mx.float32) for k in VISITS])
                    x = x * mx.rsqrt(
                        mx.maximum(mx.mean(x * x, axis=-1, keepdims=True), 1e-10)
                    )
                    logits = e.model.logits_from_hidden(h[:, -1:])[0, -1].astype(
                        mx.float32
                    )
                    other = logits.at[self.zap].add(-1e8)
                    best = mx.argmax(other)
                    values = mx.stack(
                        [
                            logits[self.zap] - mx.max(other),
                            logits[self.zap] - mx.logsumexp(other),
                        ]
                    )
                    mx.eval(
                        x,
                        best,
                        values,
                        [cache[k].state for k, _ in e.layout if k is not None],
                    )
                    self.feature = np.array(x).reshape(-1)
                    self.other = int(best.item())
                    self.meta = dict(
                        live=len(previous) + 1,
                        recent=self.recent,
                        ratio=occupancy.get(),
                        margin=values[0].item(),
                        logodds=values[1].item(),
                        original_zap=self.slot == self.zap,
                        other_token=self.other,
                        chosen_token=self.slot,
                        position=len(self.prefix),
                    )

            e._capture = capture
            locked = [anchor, *self.prefix]
            try:
                state = e.prefill(state, locked)
            finally:
                e._capture = update
            token = self.other if self.slot == self.zap else self.zap
            result = generate(
                state, previous + locked, token, maximum - len(locked), *args, **kw
            )
            result.tokens = [*self.prefix, token, *result.tokens]
            return result

        e.generate = controlled
        try:
            return fn()
        finally:
            e.generate = generate


def step(chat, office, items):
    chat.trace = []
    before = len(office.log)
    answer, finish, usage = chat.complete(
        items, TOOLS, "none", TOKEN_LIMIT, 0, 1, lambda: False, suffix=True
    )
    following = []
    for call in answer.get("tool_calls", []):
        f = call["function"]
        args = json.loads(f["arguments"])
        value = office.invoke(f["name"], args)
        following.append(dict(role="tool", tool_call_id=call["id"], content=value))
    s = chat.session
    assert s.retired_tokens == chat.model_zap_tokens and chat.length_policy is None
    trace = dict(
        live=len(s.tokens),
        retired=s.retired_tokens,
        notes=chat.memory.notes,
        start=before,
        stop=len(office.log),
        input=usage["prompt_tokens"],
        output=usage["completion_tokens"],
        internal=chat.trace,
        finish=finish,
    )
    chat.pending_results = following
    return following, answer.get("content", ""), trace


def finish(chat, office, items, trace, decision=None, replay=False):
    answer = ""
    while items and len(trace) < 8:

        def advance():
            return step(chat, office, items)

        if decision:
            items, answer, row = decision.run(advance, replay)
            decision = None
        else:
            items, answer, row = advance()
        trace.append(row)
    outcome = office.score(answer)
    outcome.update(
        trace=trace,
        complete=not bool(items),
        live=trace[-1]["live"],
        retired=trace[-1]["retired"],
        generated=sum(s["output"] for s in trace),
        note=chat.memory.note,
    )
    outcome["exact"] &= outcome["complete"] and trace[-1]["finish"] != "length"
    return outcome


def snapshot(office):
    return (
        deepcopy(office.log),
        set(office.opened),
        list(office.db.execute("SELECT * FROM posted")),
    )


def restore(office, state):
    office.log, office.opened, rows = state
    with office.db:
        office.db.execute("DELETE FROM posted")
        office.db.executemany("INSERT INTO posted VALUES (?,?,?,?)", rows)


def paired(chat, office, items, trace, store, version, path, trigger):
    engine = chat.session.backend
    saved = snapshot(office)
    version = store.save("frontier", chat, {}, version)
    decision = Decision(engine, chat)
    ordinary = finish(chat, office, items, trace.copy(), decision)
    if decision.prefix is None:
        return version, ordinary, None
    live = snapshot(office)
    branch = Agent(engine)
    try:
        record = store.restore("frontier", branch)
        assert record["revision"] == version
        restore(office, saved)
        other = finish(branch, office, items, trace.copy(), decision, True)
        assert decision.feature is not None
        np.save(path, decision.feature)
        pair = dict(
            feature=path.name,
            trigger=trigger,
            version=version,
            decision=decision.meta,
            alternative=other,
        )
        return version, ordinary, pair
    finally:
        restore(office, live)
        branch.session.close()


def surprise(chat, office, lag):
    source = office.job - lag
    item = office.jobs[source]
    region = next(k for k in item["codes"] if k != item["region"])
    prompt = f"Audit only. What was the signed {region} code for job {source}? No submissions. Answer with just the code, or UNKNOWN if unavailable."
    offset = len(office.log)
    count = len(office.rows())
    trace = []
    result = finish(chat, office, [dict(role="user", content=prompt)], trace)
    events = office.log[offset:]
    expected = item["codes"][region]
    lookups = [e["args"].get("path") for e in events if e["name"] == "read"]
    return dict(
        lag=lag,
        source=source,
        once=item["once"],
        prompt=prompt,
        expected=expected,
        answer=result["answer"],
        correct=expected in result["answer"]
        and result["complete"]
        and len(office.rows()) == count
        and trace[-1]["finish"] != "length",
        events=events,
        trace=trace,
        complete=result["complete"],
        writes=len(office.rows()) - count,
        right_file=any(
            isinstance(k, str)
            and k.removeprefix("git:") == item["source"].removeprefix("git:")
            for k in lookups
        ),
    )


def trajectory(
    engine,
    root,
    name,
    seed,
    days,
    scale,
    train=False,
    follow_up=False,
    audit_schedule=False,
    stop_if=None,
):
    path = root / (name + ".jsonl")
    if path.exists():
        rows = [json.loads(x) for x in path.read_text().splitlines()]
        if len(rows) == days or (stop_if and stop_if(rows)):
            assert all(r["seed"] == seed and r["scale"] == scale for r in rows)
            return
        path.rename(path.with_suffix(".partial-" + str(time.time_ns())))
    office = Office(seed, days, scale)
    chat = Agent(engine)
    with TemporaryDirectory(prefix="zap-branches-") as tmp, path.open("x") as file:
        store = Checkpoints(tmp, "field-v1")
        version = 0
        recent = []
        try:
            for j in range(1, days + 1):
                start = time.time()
                prompt = office.start()
                # At a day boundary deliver any final, already executed tool
                # results before the next request. Never silently drop a call.
                items = [
                    *getattr(chat, "pending_results", []),
                    dict(role="user", content=prompt),
                ]
                if j == 1:
                    items.insert(0, dict(role="system", content=SYSTEM))
                trace = []
                pair = None
                # Vary the fork point. Never synthesize a request, a note or a label.
                trigger = ("report", "submit", "report", "report", "submit")[
                    (seed + j) % 5
                ]
                if not train:
                    result = finish(chat, office, items, trace)
                else:
                    while True:
                        items, answer, row = step(chat, office, items)
                        trace.append(row)
                        if not items or len(trace) >= 7:
                            result = office.score(answer)
                            result.update(
                                trace=trace,
                                complete=not items,
                                live=row["live"],
                                retired=row["retired"],
                                generated=sum(t["output"] for t in trace),
                                note=chat.memory.note,
                            )
                            result["exact"] &= (
                                result["complete"] and row["finish"] != "length"
                            )
                            break
                        last = office.log[-1]
                        report = (
                            last["name"] == "read"
                            and last["args"].get("path") == office.file
                        )
                        submitted = last["name"] == "submit"
                        if submitted or (report and trigger == "report"):
                            version, result, pair = paired(
                                chat,
                                office,
                                items,
                                trace,
                                store,
                                version,
                                root / f"{name}-{j:03d}.npy",
                                "report" if report else "submit",
                            )
                            break
                probe = None
                if (
                    not train
                    and (days >= 100 or audit_schedule)
                    and j <= 100
                    and j % 10 == 0
                    and result["complete"]
                ):
                    probe = surprise(
                        chat, office, [1, 3, 7, 12, 21, 26, 33, 47, 66, 99][j // 10 - 1]
                    )
                if follow_up and probe and not probe["correct"] and probe["complete"]:
                    version = store.save("lookup", chat, {}, version)
                    branch = Agent(engine)
                    before = snapshot(office)
                    try:
                        store.restore("lookup", branch)
                        offset = len(office.log)
                        request = (
                            "Please try to read the original source for that job before answering. "
                            "If unavailable, say UNKNOWN. No writes. " + probe["prompt"]
                        )
                        result2 = finish(
                            branch, office, [dict(role="user", content=request)], []
                        )
                        attempts = office.log[offset:]
                        target = office.jobs[probe["source"]]["source"].removeprefix(
                            "git:"
                        )
                        found = any(
                            e["name"] == "read"
                            and str(e["args"].get("path", "")).removeprefix("git:")
                            == target
                            for e in attempts
                        )
                        probe["retry"] = dict(
                            prompt=request,
                            events=attempts,
                            correct=probe["expected"] in result2["answer"]
                            and result2["complete"]
                            and not any(e["name"] == "submit" for e in attempts),
                            right_file=found,
                            answer=result2["answer"],
                            trace=result2["trace"],
                        )
                    finally:
                        branch.session.close()
                        restore(office, before)
                elapsed = round(time.time() - start, 2)
                data = dict(
                    prompt=prompt,
                    seed=seed,
                    scale=scale,
                    seconds=elapsed,
                    primary=result,
                    pair=pair,
                    audit=probe,
                )
                file.write(json.dumps(data, separators=(",", ":")) + "\n")
                file.flush()
                if stop_if:
                    recent = [*recent[-1:], data]
                    if stop_if(recent):
                        print(name, j, "ended after two silent full turns", flush=True)
                        return
                print(
                    name,
                    j,
                    "ok",
                    int(result["exact"]),
                    "calls",
                    result["actions"],
                    "live",
                    result["live"],
                    "freed",
                    result["retired"],
                    "pair",
                    None
                    if not pair
                    else [
                        pair["trigger"],
                        int(pair["decision"]["original_zap"]),
                        int(pair["alternative"]["exact"]),
                    ],
                    elapsed,
                    flush=True,
                )
        finally:
            chat.session.close()
            office.close()


def run():
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--days", type=int, default=12)
    p.add_argument("--scale", type=int, default=2)
    p.add_argument("--train", action="store_true")
    p.add_argument("--seasons", type=int, default=1)
    p.add_argument("--head", type=Path, default=WEB)
    p.add_argument("--base", action="store_true")
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    mx.set_cache_limit(1024**3)
    engine = local_loader(RUNTIME, None, memory_head=None if args.base else args.head)
    for i in range(args.seasons):
        name = args.name + (f"-{i}" if args.seasons > 1 else "")
        trajectory(
            engine,
            args.out,
            name,
            args.seed + i,
            args.days,
            ([args.scale, 1, 7, 5][i % 4] if args.train else args.scale),
            args.train,
        )


if __name__ == "__main__":
    run()

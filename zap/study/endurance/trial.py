"""Live, unconstrained model choices. Every read, submission and Zap is generated."""

from random import Random
import argparse
import json
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace
from zap.checkpoint import Checkpoints
from zap.study.field import rollout
from zap.study.field.office import Office
from zap.study.recovery.runner import load, DEFAULT
from .verify import audit_office, read
from zap.study.field.verify import verify_job
from .desk import ticket_mode, DESK, PIN, ReferenceMemory
from .network import attach


def arm(weights, gain):
    e = load(
        SimpleNamespace(model=DEFAULT, prior=rollout.WEB if weights is None else None)
    )
    if weights:
        attach(e, weights, gain)
    return e


class TicketAgent(rollout.Agent):
    """This driver can only append new inputs. Full-transcript hashes are unused."""

    def complete(self, *args, suffix=False, **kw):
        if not suffix:
            raise ValueError("The ticket benchmark accepts new messages only")
        response = super().complete(*args, suffix=True, **kw)
        self.visible.clear()
        return response


def current(e, pin=False, locator=False):
    chat = ticket_mode(TicketAgent(e))
    if pin:
        from .desk import LabeledMemory

        chat.memory = LabeledMemory(chat.decode) if locator else ReferenceMemory()
    chat.pending_results = []
    return chat


def limit_count(row):
    return sum(
        t["finish"] == "length"
        for task in (row["primary"], row["audit"])
        if task
        for t in task["trace"]
    )


def run(a):
    digest = (
        hashlib.sha256(a.weights.read_bytes()).hexdigest() if a.weights else "installed"
    )
    dest = a.out.with_suffix(".jsonl")
    prompt_system = DESK.replace("length: low", "length: " + a.target)
    if a.pin:
        prompt_system += PIN
    config = dict(
        weights=digest,
        seed=a.seed,
        days=a.days,
        scale=a.scale,
        output=a.output,
        stop=a.stop,
        restore=a.restore,
        gain=a.gain,
        prompt=prompt_system,
        audits=a.audits,
        target=a.target,
        delayed=a.delayed,
    )
    if a.locator:
        if not a.pin:
            raise ValueError("The locator requires --pin")
        config["locator"] = True
    if a.probe_all:
        if not a.delayed or not a.audits:
            raise ValueError("--probe-all requires delayed audits")
        config["probe_all"] = True
    if a.stop_limits:
        config["stop_limits"] = a.stop_limits
    manifest = a.out.with_suffix(".json")
    if dest.exists() and not a.resume:
        raise FileExistsError(dest)
    if a.resume:
        if (
            not a.state
            or not dest.exists()
            or json.loads(manifest.read_text()) != config
        ):
            raise ValueError(
                "Resume needs the identical recipe, trial log and --state directory."
            )
    else:
        manifest.write_text(json.dumps(config, indent=2))
    if a.until and (
        a.until >= a.days or not a.state or not a.restore or a.until % a.restore
    ):
        raise ValueError("End a process segment at a scheduled durable checkpoint.")
    identity = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    e = arm(a.weights, a.gain)
    rollout.TOKEN_LIMIT = a.output
    start = monotonic()
    desk = Office(a.seed, a.days, a.scale)
    agent = current(e, a.pin, a.locator)

    from .instrument import structure

    diagnostics = []
    generate = e.generate

    def observed(*args, **kwargs):
        result = generate(*args, **kwargs)
        if len(result.tokens) >= 256:
            diagnostics.append(structure(result.tokens, agent.markers))
        return result

    e.generate = observed
    limits = 0
    good = 0
    lost = 0
    revision = 0
    try:
        with (
            TemporaryDirectory(prefix="ink-trial") as folder,
            dest.open("a" if a.resume else "x") as stream,
        ):
            store = Checkpoints(a.state or folder, identity)
            spans = {}
            previous = 0
            if a.resume:
                record = store.restore("research", agent)
                revision = record["revision"]
                agent.pending_results = record["receipt"]["pending"]
                rows = read(dest)
                previous = record["receipt"]["day"]
                if len(rows) != previous or rows[-1]["live"] != len(
                    agent.session.tokens
                ):
                    raise ValueError(
                        "Trial log differs from checkpoint. Preserve both for review."
                    )
                # Rebuild only the fictional external world. The agent gets its KV from disk.
                for row in rows:
                    spans[row["day"]] = row["blocks"]
                    assert desk.start() == row["prompt"]
                    verify_job(desk, row["primary"])
                    if row["audit"]:
                        audit_office(desk, row)
                    limits += limit_count(row)
                    good += int(row["primary"]["exact"])
                    lost = 0 if row["primary"]["exact"] else lost + 1
                assert agent.session.retired_tokens == sum(r["freed"] for r in rows)
                print(
                    "Resumed model state at day",
                    previous,
                    "with",
                    len(agent.session.tokens),
                    "tokens",
                    flush=True,
                )
            elif store.inspect("research") is not None:
                raise FileExistsError("Use a new state directory")
            for i in range(previous + 1, (a.until or a.days) + 1):
                prompt = desk.start()
                items = list(agent.pending_results)
                if i == 1:
                    items.append(dict(role="system", content=prompt_system))
                items.append(dict(role="user", content=prompt))
                prior = agent.session.retired_tokens
                primary = rollout.finish(agent, desk, items, [])
                good += int(primary["exact"])
                lost = 0 if primary["exact"] else lost + 1
                spans[i] = agent.session.issued_blocks
                audit = None
                if (
                    a.audits
                    and (
                        i % 10 in ((7, 0) if a.delayed else (5, 0))
                        or (a.probe_all and i > 2 and i % 10 == 2)
                    )
                    and primary["complete"]
                ):
                    # Surprise query alternates between current one-time handoff and old archive.
                    j = (
                        (i - 2)
                        if (i // 5) % 2 == 1
                        else max(1, i - (1 + (i * 13) % (i - 1)))
                    )
                    if a.delayed:
                        j = (
                            i - 4
                            if i % 10 != 0
                            else Random(i + a.seed).choice(
                                [k for k in range(1, i) if not desk.jobs[k]["once"]]
                            )
                        )
                    if i % 10 == 0 and desk.jobs[j]["once"]:
                        j -= 1
                    assert j < i
                    live = [
                        b.id
                        for b in agent.session.blocks.values()
                        if b.spans
                        and b.kind == "tool_result"
                        and b.name == "read"
                        and spans.get(j - 1, 0) < int(b.id[1:]) <= spans[j]
                    ]
                    at_question = agent.memory.note
                    audit = rollout.surprise(agent, desk, i - j)
                    audit.update(read_blocks=live, note_at_question=at_question)
                s = agent.session
                spans[i] = s.issued_blocks
                protected = {}
                for b in s.blocks.values():
                    if b.protected and b.spans:
                        protected[b.kind] = protected.get(b.kind, 0) + b.size
                restored = False
                if a.restore and i % a.restore == 0 and i < a.days:
                    receipt = dict(day=i, pending=agent.pending_results)
                    revision = store.save("research", agent, receipt, revision)
                    expected = (
                        s.tokens.copy(),
                        agent.memory.snapshot(),
                        s.retired_tokens,
                    )
                    s.close()
                    agent = current(e, a.pin, a.locator)
                    record = store.restore("research", agent)
                    assert (
                        record["receipt"] == receipt and record["revision"] == revision
                    )
                    agent.pending_results = record["receipt"]["pending"]
                    s = agent.session
                    assert (
                        s.tokens,
                        agent.memory.snapshot(),
                        s.retired_tokens,
                    ) == expected
                    restored = True
                row = dict(
                    seed=a.seed,
                    scale=a.scale,
                    day=i,
                    resumed=bool(previous and i == previous + 1),
                    prompt=prompt,
                    primary=primary,
                    pair=None,
                    audit=audit,
                    protected=protected,
                    restored=restored,
                    live=len(s.tokens),
                    freed=s.retired_tokens - prior,
                    blocks=s.issued_blocks,
                    resident=len(s.blocks),
                    transcript_hashes=len(agent.visible),
                    seconds=round(monotonic() - start, 2),
                )
                if diagnostics:
                    row["large_generations"] = list(diagnostics)
                    diagnostics.clear()
                limits += limit_count(row)
                print(json.dumps(row, separators=(",", ":")), file=stream, flush=True)
                print(
                    i,
                    good,
                    "pass" if primary["exact"] else "miss",
                    primary["actions"],
                    primary["generated"],
                    row["live"],
                    row["freed"],
                    audit and audit["correct"],
                    restored,
                    round(row["seconds"]),
                    flush=True,
                )
                if a.stop_limits and limits >= a.stop_limits:
                    print("Trial stopped after", limits, "output limits")
                    break
                if a.stop and lost >= a.stop:
                    break
    finally:
        agent.session.close()
        desk.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--days", type=int, default=32)
    p.add_argument("--gain", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=5276)
    p.add_argument("--scale", type=int, default=2)
    p.add_argument("--output", type=int, default=512)
    p.add_argument("--stop", type=int, default=3)
    p.add_argument("--stop-limits", type=int, default=0)
    p.add_argument("--restore", type=int, default=0)
    p.add_argument("--audits", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--locator", action="store_true")
    p.add_argument("--pin", action="store_true")
    p.add_argument("--probe-all", action="store_true")
    p.add_argument("--delayed", action="store_true")
    p.add_argument("--state", type=Path)
    p.add_argument("--target", choices=("low", "med", "high"), default="low")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--until", type=int)
    run(p.parse_args())

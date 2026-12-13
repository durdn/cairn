"""Recreate the failing read, then change just the readout with the same saved KV."""

import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from .instrument import structure
from zap.checkpoint import Checkpoints
from zap.study.recovery.runner import load, DEFAULT
from zap.study.field import rollout
from zap.study.field.office import Office
from zap.study.field.verify import verify_job
from .network import attach
from .trial import current
from .verify import OUT, read, audit_office


def replay(e, reference, cfg, data, folder, day):
    agent = current(e)
    detach = attach(e, reference)
    w = Office(cfg["seed"], cfg["days"], cfg["scale"])
    start = 0
    rollout.TOKEN_LIMIT = cfg["output"]
    if folder:
        store = Checkpoints(
            folder, sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
        )
        receipt = store.restore("research", agent)["receipt"]
        start = receipt["day"]
        agent.pending_results = receipt["pending"]
    if start >= day:
        raise ValueError(
            "Saved state already passed the failure. Omit --state to replay from day one."
        )
    try:
        for row in data[: day - 1]:
            assert row["prompt"] == w.start()
            if w.job <= start:
                verify_job(w, row["primary"])
                if row["audit"]:
                    audit_office(w, row)
                continue
            items = list(agent.pending_results)
            if w.job == 1:
                items.append(dict(role="system", content=cfg["prompt"]))
            items.append(dict(role="user", content=row["prompt"]))
            primary = rollout.finish(agent, w, items, [])
            assert json.loads(json.dumps(primary)) == row["primary"], (
                f"Diverged before the branch, job {w.job}"
            )
            if row["audit"]:
                q = rollout.surprise(agent, w, row["audit"]["lag"])
                assert all(q[k] == row["audit"][k] for k in q)
            assert len(agent.session.tokens) == row["live"]
            print("matched", w.job, flush=True)
        assert w.start() == data[day - 1]["prompt"]
        items, _, initial = rollout.step(
            agent, w, [dict(role="user", content=data[day - 1]["prompt"])]
        )
        assert items and initial == data[day - 1]["primary"]["trace"][0]
        assert w.log == data[day - 1]["primary"]["events"][: len(w.log)]
        return agent, w, items, initial
    finally:
        detach()


def run(a):
    data = read(OUT / (a.run + ".jsonl"))
    cfg = json.loads((OUT / (a.run + ".json")).read_text())
    ref = OUT / a.reference
    assert sha256(ref.read_bytes()).hexdigest() == cfg["weights"]
    e = load(SimpleNamespace(model=DEFAULT, prior=None))
    agent, w, items, initial = replay(e, ref, cfg, data, a.state, a.day)
    saved = rollout.snapshot(w)
    results = []
    with TemporaryDirectory() as folder:
        store = Checkpoints(folder, "readout-branch")
        store.save("fork", agent, {}, 0)
        agent.session.close()
        rollout.TOKEN_LIMIT = a.output
        plans = [(ref, g) for g in (1.0, 0.8, 0.5, 0.0)] + [
            (OUT / f, 1.0) for f in a.compare
        ]
        for path, gain in plans:
            rollout.restore(w, deepcopy(saved))
            assert len(w.log) == 1 and not w.rows()
            probe = current(e)
            store.restore("fork", probe)
            details = []
            detach = attach(e, path, gain)
            gen = e.generate

            def observe(*args, **kw):
                result = gen(*args, **kw)
                details.append(structure(result.tokens, probe.markers))
                return result

            e.generate = observe
            try:
                out = rollout.finish(probe, w, items, [initial])
                kept = sum(
                    code in out["note"] for code in w.jobs[w.job]["codes"].values()
                )
                record = dict(
                    weights=path.name,
                    gain=gain,
                    exact=out["exact"],
                    kept=kept,
                    note=out["note"],
                    zap_args=[z["args"] for t in out["trace"] for z in t["internal"]],
                    limit=a.output,
                    generated=out["generated"] - initial["output"],
                    calls=[i["name"] for i in out["events"]],
                    times_zapped=sum(len(t["internal"]) for t in out["trace"]),
                    generations=details,
                )
                print(record, flush=True)
                results.append(record)
            finally:
                detach()
                probe.session.close()
    w.close()
    with a.out.open("x") as f:
        json.dump(dict(day=a.day, run=a.run, results=results), f, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="marathon")
    p.add_argument("--reference", default="cosine.e18.npz")
    p.add_argument("--compare", nargs="*", default=[])
    p.add_argument("--day", type=int, default=38)
    p.add_argument("--state", type=Path)
    p.add_argument("--out", type=Path, default=OUT / "fork.json")
    p.add_argument("--output", type=int, default=512)
    run(p.parse_args())

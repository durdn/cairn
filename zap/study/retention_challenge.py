"""One cost-sensitive follow-up fit and a frozen, fresh three-job comparison."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from zap.action_lora import install
from zap.service import local_loader
from .action_rollouts import Recorder
from .action_train import OUT, train
from .core import RUNTIME
from .daily_desk import load_adapter
from .desk_coach import DeskCoach
from .hardening_run import persist, run
from .performance_cases import OUT as PERFORMANCE
from .work_orders import Job, Order, delivered_clearances, reviewed_fields
from .workshop import JOBS, Workshop
from .trend_cue import run_pair

PRACTICE = [
    Job(
        "museum transfer practice",
        10,
        85,
        "low",
        "minimal",
        391842,
        ("blind", "blind", "revision"),
        file_changes=True,
    ),
    Job(
        "claims desk practice",
        12,
        95,
        "med",
        "low",
        819427,
        ("queue", "balance", "blind", "window"),
        file_changes=True,
    ),
]
CHALLENGE = [
    Job(
        "island transfer",
        12,
        85,
        "low",
        "minimal",
        719243,
        ("blind", "freight", "blind", "window"),
    ),
    Job(
        "opening settlement",
        14,
        115,
        "med",
        "low",
        249187,
        ("balance", "queue", "revision"),
        file_changes=True,
    ),
    replace(
        JOBS[1], name="rental bookings", seed=738162, effort="medium", target="high"
    ),
]


class RetentionRecorder(Recorder):
    def target(self, text, original):
        if self.part == "work" and not self.private_steps and self.order.reads:
            last = self.order.reads[-1]
            order = self.order
            if last in order.single and order.blind_tags[last] not in order.reads:
                return (1, "hold_for_ticket")
            source = order.tickets.get(last, last)
            if source in order.entries:
                i = order.entries[source]
                if order.selected.get(i + 1) != order.expected[i]:
                    if source in order.single:
                        # Task requires filing. Wait until an actual submission
                        # acknowledges this one-use selection before clearing it.
                        return (
                            2 if order.expected[i] in text.upper() else 1,
                            "carry_single_source",
                        )
                    if order.job.file_changes and order.expected[i] in text.upper():
                        return (2, "await_filing")
        return super().target(text, original)


def main(out):
    from omlx.patches.inkling2.model import _linear, _logit_tail

    engine = local_loader(RUNTIME, None)
    original = engine.model.lm_head
    mx.set_cache_limit(1024**3)
    coach = DeskCoach(engine, load_adapter(PERFORMANCE.parent / "focused-desk"))
    first = json.loads((out / "selection.json").read_text())["candidate"]
    primary = out / ("action-lora.npz" if first == "full" else "action-lora-half.npz")
    install(engine.model, engine.tokenizer, primary)
    observer = RetentionRecorder(engine)
    # Follow the first candidate's choices, then fit a replacement against
    # the unchanged base-head logits at those exact observed hidden states.
    observer.project = lambda h: _logit_tail(
        _linear(original, h), engine.model._softcap, engine.model._vocab_bias
    )
    engine.generate = observer
    for i, job in enumerate(PRACTICE):
        feature = out / f"retention-features-{i}.npz"
        if feature.exists():
            continue
        observer.rows = []
        print("retention practice", job.name, flush=True)
        row = run(engine, job, first, coach, out, "retention practice", observer)
        x, b, other, y, kinds = map(np.array, zip(*observer.rows))
        np.savez_compressed(
            feature, x=x.astype("f2"), base=b, others=other, labels=y, kinds=kinds
        )
        persist(out / "retention-practice.jsonl", row)
    engine.generate = observer.generate
    train(out, trajectories=True, retention=True)
    path = out / "retention-challenge.jsonl"
    done = (
        {(r["job"], r["arm"]) for r in map(json.loads, path.read_text().splitlines())}
        if path.exists()
        else set()
    )
    for j, job in enumerate(CHALLENGE):
        arms = ["current", first, "retention"]
        for arm in arms[j:] + arms[:j]:
            if (job.name, arm) in done:
                continue
            engine.model.lm_head = original
            if arm != "current":
                install(
                    engine.model,
                    engine.tokenizer,
                    primary if arm == first else out / "retention-lora.npz",
                )
            order = Workshop(job) if job.modes == ("calendar",) else Order(job)
            print("fresh challenge", job.name, arm, flush=True)
            row = run(engine, job, arm, coach, out, "retention challenge", order=order)
            row["reviewed_fields"] = reviewed_fields(
                row["audit_answer"],
                [order.surprise, order.revised, order.retained_value, "UNKNOWN"],
            )
            row["verified_actions"] = row["main"]["filed"]
            row["task_success"] = (
                row["main"]["exact"]
                if isinstance(order, Workshop)
                else (
                    delivered_clearances(row["main_answer"], order.expected)
                    and (
                        row["verified_actions"] is None
                        or row["verified_actions"] == job.stages
                    )
                )
            )
            persist(path, row)
            print(row["main"], row["audit"], row["early_archive_loss"], flush=True)

    run_pair(engine, coach, out, original, first, primary)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    main(ap.parse_args().out)

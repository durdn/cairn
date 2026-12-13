"""Replay the first truncated job of each policy with DSH's output budget."""

import argparse
from pathlib import Path
import json

import mlx.core as mx
from zap.service import local_loader
from zap.study.core import RUNTIME
from . import rollout
from .office import OUT
from .report import read


def comparable(row):
    # Elapsed time is excluded. No model output or tool argument is discarded.
    return {k: v for k, v in row.items() if k != "seconds"}


def compare(reference, replay, day, index):
    same_days = sum(
        comparable(a) == comparable(b)
        for a, b in zip(reference[: day - 1], replay[: day - 1])
    )
    old, new = (run[day - 1]["primary"] for run in [reference, replay])
    offset = old["trace"][index]["start"]
    same_prefix = (
        old["trace"][:index] == new["trace"][:index]
        and old["events"][:offset] == new["events"][:offset]
        and len(new["trace"]) > index
        and old["trace"][index]["input"] == new["trace"][index]["input"]
    )
    return dict(
        day=day,
        step=index + 1,
        matched_days=same_days,
        matched=bool(same_days == day - 1 and same_prefix),
        before=old,
        after=new,
    )


def run(root, name):
    reference = read(root / (name + ".jsonl"))
    day = next(
        (
            p["job"]
            for r in reference
            if (p := r["primary"])["trace"][-1]["finish"] == "length"
        ),
        None,
    )
    if day is None:
        return
    index = len(reference[day - 1]["primary"]["trace"]) - 1
    head = (
        rollout.WEB
        if name == "installed"
        else root / ((root / "choice.txt").read_text().strip() + ".npz")
    )
    engine = local_loader(RUNTIME, None, memory_head=head)
    original = rollout.step
    step_number = 0

    def extended(chat, office, items):
        nonlocal step_number
        if office.job != day:
            return original(chat, office, items)
        step_number += 1
        old = rollout.TOKEN_LIMIT
        try:
            if step_number > index:
                rollout.TOKEN_LIMIT = 32768
            return original(chat, office, items)
        finally:
            rollout.TOKEN_LIMIT = old

    rollout.step = extended
    tag = "budget-" + name
    try:
        rollout.trajectory(
            engine,
            root,
            tag,
            reference[0]["seed"],
            day,
            reference[0]["scale"],
            audit_schedule=True,
        )
    finally:
        rollout.step = original
    result = compare(reference, read(root / (tag + ".jsonl")), day, index)
    (root / (tag + ".json")).write_text(json.dumps(result, indent=2) + "\n")
    print(
        name,
        day,
        result["matched"],
        result["after"]["exact"],
        result["after"]["generated"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("policy", choices=("installed", "candidate"))
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    mx.set_cache_limit(1024**3)
    run(args.out, args.policy)

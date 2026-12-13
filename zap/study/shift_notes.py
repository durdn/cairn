"""Replay a failed route with a writable progress file. Score work and notes independently."""

import argparse
import json
from pathlib import Path

import mlx.core as mx

from zap.action_lora import install
from zap.service import local_loader
from .action_train import OUT
from .core import RUNTIME
from .daily_desk import load_adapter
from .desk_coach import DeskCoach
from .hardening_run import persist, run
from .performance_cases import OUT as PERFORMANCE
from .work_orders import CODE, HELD, Order
from .workshop import schema


class ProgressFile(Order):
    tools = [
        schema(
            "append",
            "Append your own short entry to progress.txt. You can reopen it with read.",
            {"line": "string"},
        )
    ]

    def __init__(self, job):
        super().__init__(job)
        self.notes = []
        self.work_reads = 0
        self.work_notes = []

    def change_shift(self):
        self.work_notes = self.notes.copy()
        return super().change_shift()

    def call(self, name, args):
        if name == "append":
            line = args.get("line")
            if (
                not isinstance(line, str)
                or not line.strip()
                or len(line) > 512
                or len(self.notes) >= 96
            ):
                return "Invalid entry. Use a short nonempty line, up to 512 characters."
            self.notes.append(line)
            return "Entry saved to progress.txt."
        if name == "read" and args.get("path") in ("progress.txt", "./progress.txt"):
            self.reads.append("progress.txt")
            self.work_reads += not self.followup
            return "\n".join(self.notes) or "(empty)"
        return super().call(name, args)


def main(out):
    engine = local_loader(RUNTIME, None)
    mx.set_cache_limit(1024**3)
    original = engine.model.lm_head
    selected = json.loads((out / "selection.json").read_text())["candidate"]
    coach = DeskCoach(engine, load_adapter(PERFORMANCE.parent / "focused-desk"))
    path = out / "progress-file.jsonl"
    done = (
        {(r["phase"], r["arm"]) for r in map(json.loads, path.read_text().splitlines())}
        if path.exists()
        else set()
    )
    job = HELD[0]
    for phase, tip, arms in (
        ("file available", "", ("current", selected)),
        (
            "file with habit",
            "For a multi-part job, append the part, exact verified result and source to progress.txt as you work. Read it before giving your final handoff.",
            (selected, "current"),
        ),
    ):
        for arm in arms:
            if (phase, arm) in done:
                continue
            engine.model.lm_head = original
            if arm != "current":
                install(
                    engine.model,
                    engine.tokenizer,
                    out
                    / ("action-lora.npz" if arm == "full" else "action-lora-half.npz"),
                )
            order = ProgressFile(job)
            print(phase, arm, flush=True)
            result = run(engine, job, arm, coach, out, phase, order=order, guidance=tip)
            values = {
                x.upper() for line in order.work_notes for x in CODE.findall(line)
            }
            result.update(
                note_count=len(order.work_notes),
                noted_codes=sum(x in values for x in order.expected),
                reopened_notes=order.work_reads,
            )
            print(result["main"], result["audit"], result["noted_codes"], flush=True)
            persist(path, result)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    main(ap.parse_args().out)

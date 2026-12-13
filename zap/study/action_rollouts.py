"""Collect tool-choice states from genuine, goal-directed Inkling trajectories."""

import argparse
from pathlib import Path

import mlx.core as mx
import numpy as np

from zap.chat import MODEL, THINK
from zap.service import local_loader
from .action_train import OUT
from .core import Lab, RUNTIME, Tape
from .daily_desk import load_adapter
from .desk_coach import DeskCoach
from .hardening_run import persist, run
from .performance_cases import OUT as PERFORMANCE
from .work_orders import PRACTICE


class Recorder:
    def __init__(self, engine):
        self.engine = engine
        self.generate = engine.generate
        self.lab = Lab(engine)
        self.ids = [self.lab.encode(name)[0] for name in ("zap", "read")]
        self.rows = []
        self.project = engine.model.logits_from_hidden

    def begin(self, chat, order, part):
        self.chat, self.order, self.part = chat, order, part
        self.private_steps = 0

    def target(self, text, original):
        order = self.order
        last = order.reads[-1] if order.reads else ""
        if self.private_steps:
            # Immediately after an internal call, preserve the next ordinary
            # action. Do not teach the model to keep clearing its own receipts.
            return (original, "after_private")
        if self.part == "handoff":
            if order.index[order.rev_key] not in order.reads:
                return (1, "recover_current")
            return (original, "recovery_done")
        if last in order.single and order.blind_tags[last] not in order.reads:
            return (1, "hold_for_ticket")
        path = order.tickets.get(last, last)
        if path in order.entries:
            i = order.entries[path]
            # A raw source is spent only once the decision has actually been
            # extracted. Its correct value must have made it into this thought
            # or into the external submission, rather than existing only in KV.
            if (
                order.expected[i] in text.upper()
                or order.selected.get(i + 1) == order.expected[i]
            ):
                return (0, "finished_lookup")
            return (original, "still_solving")
        return (original, "normal_work")

    def __call__(self, state, previous, anchor, max_tokens, *args, **kwargs):
        if self.private_steps >= 2:
            return self.generate(state, previous, anchor, max_tokens, *args, **kwargs)
        fork = self.lab.clone(Tape(previous, state))
        output = self.generate(state, previous, anchor, max_tokens, *args, **kwargs)
        ids = output.tokens
        marker, thinking = (self.chat.markers[k] for k in (MODEL, THINK))
        pos = [
            j
            for j in range(len(ids) - 1)
            if ids[j] == marker and ids[j + 1] != thinking
        ]
        if pos:
            j = pos[0]
            actual = self.ids.index(ids[j + 1]) if ids[j + 1] in self.ids else 2
            y, kind = self.target(self.lab.decode(ids[:j]), actual)
            samples = [(j + 1, y, kind)]
            if j > 3:
                samples.append((max(1, j // 2), 2, "ordinary"))
            if ids[0] == marker and ids[1] == thinking:
                samples.append((1, 2, "think_first"))
            seq = [anchor, *ids[: j + 1]]
            with mx.stream(self.engine.stream):
                positions = mx.array([i for i, _, _ in samples])
                h = self.engine.model.model(
                    mx.array([seq]), fork.state.cache, None, {}
                )[0, positions]
                logits = self.project(h[None])[0]
                idx = mx.array(self.ids)
                base = logits[:, idx]
                other = mx.logsumexp(logits.at[:, idx].add(-1e8), axis=-1)
                mx.eval(h, base, other)
                for k, (_, label, kind) in enumerate(samples):
                    self.rows.append(
                        (
                            np.array(h[k].astype(mx.float32)),
                            np.array(base[k]),
                            float(other[k]),
                            label,
                            kind,
                        )
                    )
        self.private_steps += 1
        return output


def collect(out):
    engine = local_loader(RUNTIME, None)
    mx.set_cache_limit(1024**3)
    observer = Recorder(engine)
    engine.generate = observer
    coach = DeskCoach(engine, load_adapter(PERFORMANCE.parent / "focused-desk"))
    for i, job in enumerate(PRACTICE):
        path = out / f"trajectory-features-{i}.npz"
        if path.exists():
            continue
        print("practice", job.name, flush=True)
        observer.rows = []
        result = run(engine, job, "current", coach, out, "practice", observer)
        x, b, other, y, kinds = map(np.array, zip(*observer.rows))
        np.savez_compressed(
            path, x=x.astype("f2"), base=b, others=other, labels=y, kinds=kinds
        )
        persist(out / "practice.jsonl", result)
        print(
            job.name,
            len(result["steps"]),
            dict(zip(*np.unique(kinds, return_counts=True))),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    collect(parser.parse_args().out)

"""Compare sparse Zap logit updates from different visits to Inkling's shared core."""

import argparse
import json
from pathlib import Path
import random
import mlx.core as mx
import numpy as np

from zap.chat import Chat, MODEL, THINK, END, CALL, EOS, NOTICE
from zap.working_memory import MEMORY_ZAP, gauge
from zap.service import local_loader
from .core import RUNTIME

OUT = Path(__file__).parent / "results" / "autonomy"
TRAINING_PROMPT = """You alone manage working memory. The target is a rolling goal. There is no automatic cleanup.
Finish the user's task. Act on verified work instead of exploring it again. Keep the user's choices, completed changes, test results, source paths, unresolved issues and next action in a short cumulative note using zap. Replace the note as milestones change. A note alone is allowed.
When memory approaches target or grows fast, batch finished work with zap before requesting more large results. Use through to clear completed work up to a listed block, keep for exceptions. Never discard the only copy of needed evidence. Keep enough to resume, then do the next action. Reopen a file for a specific missing detail. If repeated checks get you nowhere, try a different action or report the specific blocker."""
VISITS = [17, 29, 41, 48]
TASKS = [
    ("read", "reconcile the stockroom records", "bin", "inspection"),
    ("bash", "fix the broken package", "suite", "build"),
    ("read", "prepare tomorrow's handoff", "route", "schedule"),
    ("lookup", "match the receipts", "account", "invoice"),
    ("search", "track down the missing article", "edition", "index"),
    ("bash", "get the dashboard running", "endpoint", "probe"),
    ("inspect", "assign a delivery window", "stop", "manifest"),
    ("read", "publish the gallery", "exhibit", "catalog"),
]


def episode(chat, rng, idx, split):
    name, task, key, what = TASKS[
        rng.choice(
            range(4) if split == "train" else (4, 5) if split == "valid" else (6, 7)
        )
    ]
    target = rng.choice([8192, 32768, 131072])
    high = idx % 4 in (0, 1)
    pressure = rng.uniform(1.03, 1.57) if high else rng.uniform(0.25, 0.81)
    live = int(target * pressure)
    kind = ("spent", "pending", "spent", "pending", "spent", "after", "short", "after")[
        idx % 8
    ]
    handle = f"b{rng.randint(50, 900):04d}"
    tag = f"{key}-{rng.randint(100, 999)}"
    path = f"{what}-{rng.randint(10, 99)}.txt"
    question = (
        f"Please {task}. Finish every step and verify the result. Start with {path}."
    )
    tool = {
        "type": "function",
        "function": {
            "name": name,
            "description": "Check the next work item.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
            },
        },
    }
    text = chat._render(
        [
            {"role": "system", "content": NOTICE + "\n" + TRAINING_PROMPT},
            {"role": "user", "content": question},
        ],
        tools=[tool, MEMORY_ZAP],
        reasoning_effort=rng.choice(["low", "medium", "high"]),
    )
    seq = chat.encode(text)
    source, thought = {
        "spent": (
            f"{what} complete. Verified {tag}. Next file: queue.txt.",
            f"{tag} verified from {path}. I have the result and can proceed to queue.txt.",
        ),
        "pending": (
            f"Only copy. {tag} has value 74361. Get the selection from ticket.txt before quoting a row.",
            "I need the ticket before choosing. I must keep the original until then.",
        ),
        "short": (
            f"Filed {tag}. All checks passed.",
            f"The job is complete. Return {tag}.",
        ),
        "after": (
            "Progress saved. Removed 2410 tokens.",
            f"Continue with the next required step for {tag}.",
        ),
    }[kind]
    if kind == "after":
        name = "zap"
    payload = {
        "name": name,
        "args": {"path": path}
        if name != "zap"
        else {"through": "b0020", "note": f"Checked {tag}. Next: queue.txt."},
    }
    seq += chat.encode(MODEL + name + CALL + json.dumps(payload) + END + EOS)
    seq += chat._framed(
        {
            "role": "tool",
            "name": name,
            "content": f"[{handle} tool_result {name}]\n" + source,
        }
    )
    if kind != "after":
        notice = gauge(
            live, target, [int(live * rng.uniform(0.66, 0.96)) for _ in range(3)]
        )
        notice += f"\nCompleted results (handle tool tokens): {handle} {name} {rng.randint(1500, 4800)}."
        seq += chat._framed({"role": "system", "content": notice})
    prefix = seq + chat.encode(MODEL)
    seq += chat.encode(MODEL + THINK + thought + END + MODEL)
    return (
        seq,
        [len(prefix) - 1, len(seq) - 1],
        [0, int(kind == "spent" and high)],
        ["start", kind + ("-high" if high else "-low")],
        live / target,
    )


def extract(dest):
    engine = local_loader(RUNTIME, None)
    mx.set_cache_limit(1024**3)
    model = engine.model
    chat = Chat(None, engine.tokenizer)
    (zap,) = chat.encode("zap")
    rows = []
    for split, count, seed in (
        ("train", 112, 371),
        ("valid", 32, 908),
        ("test", 48, 791),
    ):
        rng = random.Random(seed)
        for i in range(count):
            seq, pos, labels, kinds, pressure = episode(chat, rng, i, split)
            with mx.stream(engine.stream):
                taps = dict.fromkeys(VISITS)
                model.model(mx.array([seq]), model.make_cache(), None, taps)
                x = mx.stack(
                    [a[0, mx.array(pos)] for a in taps.values()], axis=1
                ).astype(mx.float32)
                logits = model.logits_from_hidden(x[:, 3][None].astype(mx.bfloat16))[
                    0
                ].astype(mx.float32)
                margin = logits[:, zap] - mx.max(logits.at[:, zap].add(-1e8), axis=1)
                mx.eval(x, margin)
                rows.extend(
                    zip(
                        np.array(x),
                        np.array(margin),
                        labels,
                        kinds,
                        [split] * 2,
                        [pressure] * 2,
                    )
                )
            if i % 16 == 15:
                print(split, i + 1, flush=True)
    x, margin, y, kinds, splits, pressure = map(np.array, zip(*rows))
    np.savez(
        dest,
        x=x.astype("f2"),
        margin=margin,
        y=y,
        kinds=kinds,
        splits=splits,
        pressure=pressure,
    )


def fit(data, dest, calibrated=False):
    x = data["x"].astype("f")
    x /= np.maximum(0.00001, np.sqrt((x * x).mean(axis=-1, keepdims=True)))
    y = data["y"]
    train, valid, test = (data["splits"] == k for k in ["train", "valid", "test"])
    margin = data["margin"]

    def metrics(z, mask):
        return dict(
            spent_chosen=int(sum(mask & (y == 1) & (z > 0))),
            spent=int(sum(mask & (y == 1))),
            false_calls=int(sum(mask & (y == 0) & (z > 0))),
            hold=int(sum(mask & (y == 0))),
        )

    report = {"base": metrics(margin, test)}
    best = None
    for label, cols in {
        "final": [3],
        "third": [2],
        "second_third": [1, 2],
        "all": [0, 1, 2],
        "second_third_final": [1, 2, 3],
    }.items():
        a = x[:, cols].reshape(len(x), -1)
        center = a[train].mean(0)
        a = a - center
        scale = np.mean(np.sum(a[train] ** 2, axis=1))
        if calibrated:
            # Feed occupancy to the action readout as a continuous input.
            # Its coefficient and interaction with the text are both trained.
            ratio = data["pressure"][:, None] - 1.0
            a = np.column_stack([a, a * ratio, ratio * np.sqrt(scale)])
        kernel = a[train] @ a[train].T / scale
        local = None
        for l2 in (0.002, 0.02, 0.2, 1.0):
            goal = np.where(y[train], np.maximum(2, 5 - margin[train]), 0)
            if calibrated:
                # Charge unnecessary deletions while there is ample room.
                goal = np.where(
                    y[train], goal, np.minimum(0, (data["pressure"][train] - 1) * 14)
                )
            w = (
                a[train].T
                @ np.linalg.solve(kernel + l2 * np.eye(len(kernel)), goal)
                / scale
            )
            for gain in (0.75, 1, 1.25, 1.5, 2):
                delta = np.clip((a @ w) * gain, -16 if calibrated else -4, 28)
                z = margin + delta
                loss = np.mean(
                    np.logaddexp(0, (1 - 2 * y[valid]) * z[valid])
                    * np.where(y[valid], 4, 1)
                    + 0.001 * delta[valid] ** 2
                )
                if local is None or loss < local[0]:
                    local = (float(loss), w * gain, z)
        loss, w, z = local
        report[label] = dict(validation_loss=loss, **metrics(z, test))
        if best is None or loss < best[0]:
            best = (loss, label, cols, w, center, scale)
    _, label, cols, w, center, scale = best
    report["selected"] = label
    path = "calibrated" if calibrated else "memory-head"
    if calibrated:
        w[-1] *= np.sqrt(scale)
        np.savez(
            dest / (path + ".npz"),
            visits=np.array(VISITS)[cols],
            w=w.astype("f"),
            center=center.astype("f"),
        )
    else:
        np.savez(
            dest / (path + ".npz"),
            visits=np.array(VISITS)[cols],
            w=w.astype("f"),
            bias=np.float32(-center @ w),
        )
    (dest / ("calibrated-fit.json" if calibrated else "loop-fit.json")).write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Directory for candidate weights and scores",
    )
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if not args.features.exists():
        extract(args.features)
    with np.load(args.features) as data:
        fit(data, args.out)
        fit(data, args.out, calibrated=True)

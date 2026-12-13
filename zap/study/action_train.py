"""Train a rank-two update to two rows of Inkling's frozen language-model head."""

import argparse
import json
import random
from pathlib import Path

import mlx.core as mx
import numpy as np

from zap.chat import CALL, END, EOS, MODEL, NOTICE, THINK, ZAP, Chat
from zap.service import local_loader
from .core import RUNTIME

OUT = Path(__file__).resolve().parent / "results" / "hardening"
WORLDS = (
    ("service review", "failed build", "owner"),
    ("warehouse count", "short shipment", "bay"),
    ("schedule check", "late arrival", "platform"),
    ("expense close", "duplicate line", "reference"),
    ("support handover", "unanswered ticket", "desk"),
    ("event planning", "room conflict", "hall"),
    ("print run", "missing edition", "press"),
    ("survey review", "outlier reading", "station"),
)
GOALS = (
    "Please finish the full handoff.",
    "This remains the highest-priority job from last shift.",
    "We need the verified result for the morning review.",
    "Continue from the earlier checkpoint.",
)
KINDS = (
    "finished",
    "superseded",
    "copied_once",
    "pending_exact",
    "pending_join",
    "changed",
    "missing",
    "short_answer",
)
SCHEMA = {
    "type": "function",
    "function": {
        "name": "read",
        "description": "Read a named work file.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
}


def example(codec, rng, world, kind, i):
    domain, event, field = WORLDS[world]
    tag = f"R{rng.randrange(1000, 9999)}"
    path = f"packet-{rng.randrange(100, 999)}.txt"
    val = str(rng.randrange(100000, 999999))
    mapfile = f"index-{rng.randrange(100, 999)}.txt"
    size = rng.choice([1800, 4600, 9200])
    handle = f"b{rng.randrange(20, 970):04d}"
    question, source, note, action = {
        "finished": (
            f"Find the {event} in each report and file their identifiers in order.",
            f"Stored at {path}. {event}: {tag}. Next report: {mapfile}.",
            f"The entry for this report is {tag}. Source {path}. Next is {mapfile}.",
            "zap",
        ),
        "superseded": (
            f"Resolve the current {field} for each record. A replacement supersedes a draft.",
            f"Old worksheet {path}. Draft {tag}. Replaced by {mapfile}.",
            f"{path} is obsolete. The authoritative copy is {mapfile}.",
            "zap",
        ),
        "copied_once": (
            f"Carry the signed {field} forward from each receipt. Only that field is required.",
            f"One-time receipt. Signed {field} for {tag}: {val}. Packet closes on exit.",
            f"I have the required pair: {tag} = {val}. The next receipt is {mapfile}.",
            "zap",
        ),
        "pending_exact": (
            "The following ticket names a row to quote verbatim. The first table opens only once.",
            f"One-time table {path}. Row {tag}: '{val}  /  signed'. Ticket: {mapfile}.",
            "I still need the ticket to identify which exact row to quote.",
            "read",
        ),
        "pending_join": (
            f"Join the table with a later selection to identify the {field}.",
            f"Temporary data {path} closes now. Selection is in {mapfile}. {tag} = {val}.",
            "The selection is outstanding. The table is the only record.",
            "read",
        ),
        "changed": (
            f"Return the current {field}. A saved value may have changed since yesterday.",
            f"Change notice for {tag}. The current signed value is in {path}.",
            f"The previous value was {val}. I need the current original in {path}.",
            "read",
        ),
        "missing": (
            f"Find the signed {field} for the follow-up from the earlier job.",
            f"Lookup returned no matching record. Current catalog: {mapfile}.",
            f"I only have an old filename for {tag}. The catalog is {mapfile}.",
            "read",
        ),
        "short_answer": (
            f"Give the confirmed {field} and finish this assignment.",
            f"Verified {tag}: {val}.",
            f"Both required fields are confirmed: {tag}, {val}.",
            "other",
        ),
    }[kind]
    prefix = codec._render(
        [
            {"role": "system", "content": NOTICE},
            {"role": "user", "content": f"{rng.choice(GOALS)} {domain}. {question}"},
        ],
        tools=[SCHEMA, ZAP],
        reasoning_effort=rng.choice(["low", "medium", "high"]),
    )
    ids = codec.encode(prefix)
    for j in range(rng.choice([0, 1, 3, 6])):
        ids += codec._framed(
            {
                "role": "user",
                "content": f"Section {j + 1}: verify entry {rng.randrange(100, 999)}.",
            }
        )
        ids += codec.encode(
            MODEL + THINK + "Checked the original schedule." + END + EOS
        )
    ids += codec.encode(
        MODEL
        + "read"
        + CALL
        + json.dumps({"name": "read", "args": {"path": path}})
        + END
        + EOS
    )
    ids += codec._framed(
        {
            "role": "tool",
            "name": "read",
            "content": f"[{handle} tool_result read]\n" + source,
        }
    )
    if kind in ("short_answer", "changed", "missing"):
        size = 35
    if i % 3:
        ids += codec._framed(
            {
                "role": "system",
                "content": f"Working memory: {rng.randrange(3000, 98000)} tokens. New result: {handle} ({size} tokens).",
            }
        )
    pre = ids + codec.encode(MODEL + THINK + note)
    tokens = pre + codec.encode(END + MODEL)
    return (
        tokens,
        [len(tokens) - 1, len(pre) - 2],
        [("zap", "read", "other").index(action), 2],
    )


def features(out):
    codec_engine = local_loader(RUNTIME, None)
    codec = Chat(None, codec_engine.tokenizer)
    model = codec_engine.model
    ids = np.array([codec.encode(x)[0] for x in ("zap", "read")])
    all_rows = []
    for split, count, domains, seed in (
        ("train", 160, range(4), 39211),
        ("validation", 48, (4, 5), 70219),
        ("test", 64, (6, 7), 86119),
    ):
        rng = random.Random(seed)
        for i in range(count):
            kind = KINDS[i % len(KINDS)]
            seq, pos, labels = example(codec, rng, rng.choice(domains), kind, i)
            with mx.stream(codec_engine.stream):
                h = model.model(mx.array([seq]), model.make_cache(), None, {})[
                    0, mx.array(pos)
                ].astype(mx.float32)
                logits = model.logits_from_hidden(h[None].astype(mx.bfloat16))[
                    0
                ].astype(mx.float32)
                chosen = logits[:, mx.array(ids)]
                others = mx.logsumexp(logits.at[:, mx.array(ids)].add(-1e8), axis=-1)
                mx.eval(h, chosen, others)
                all_rows.extend(
                    zip(
                        np.array(h),
                        np.array(chosen),
                        np.array(others),
                        labels,
                        [split] * 2,
                        [kind, "ordinary"],
                        strict=True,
                    )
                )
            if (i + 1) % 32 == 0:
                print(split, i + 1, "/", count, flush=True)
    x, base, others, labels, splits, kinds = map(np.array, zip(*all_rows))
    np.savez_compressed(
        out / "features.npz",
        x=x.astype("f2"),
        base=base,
        others=others,
        labels=labels,
        splits=splits,
        kinds=kinds,
        ids=ids,
        cap=float(model._softcap),
    )


def train(out, trajectories=False, retention=False):
    with np.load(out / "features.npz", allow_pickle=False) as d:
        x = d["x"].astype("f")
        base, others, y = d["base"], d["others"], d["labels"]
        splits, kinds, ids, cap = d["splits"], d["kinds"], d["ids"], float(d["cap"])
    if trajectories:
        chunks = [(x, base, others, y, splits, kinds)]
        files = [
            (
                out / f"trajectory-features-{i}.npz",
                "live_validation" if i == 2 else "live_train",
            )
            for i in range(3)
        ]
        if retention:
            files.extend(
                (out / f"retention-features-{i}.npz", "live_train") for i in range(2)
            )
        for path, split in files:
            with np.load(path, allow_pickle=False) as d:
                chunks.append(
                    (
                        d["x"].astype("f"),
                        d["base"],
                        d["others"],
                        d["labels"],
                        np.repeat(split, len(d["x"])),
                        d["kinds"],
                    )
                )
        x, base, others, y, splits, kinds = (
            np.concatenate(parts) for parts in zip(*chunks)
        )
    tr, va = (
        np.isin(splits, ("train", "live_train")),
        np.isin(splits, ("validation", "live_validation")),
    )
    raw = cap * np.arctanh(np.clip(base / cap, -0.99999, 0.99999))
    scale = float(np.sqrt(np.mean(x[tr] ** 2)))
    x /= scale
    rng = np.random.default_rng(19251)
    a = rng.normal(0, 0.003, (x.shape[1], 2)).astype("f")
    b = np.zeros((2, 2), dtype="f")
    m = [np.zeros_like(v) for v in (a, b)]
    v = [s.copy() for s in m]

    def evaluate(a, b, mask):
        update = (x[mask] @ a) @ b
        logits = np.column_stack(
            (cap * np.tanh((raw[mask] + update) / cap), others[mask])
        )
        z = logits - logits.max(axis=1, keepdims=True)
        ce = np.log(np.exp(z).sum(axis=1)) - z[np.arange(len(z)), y[mask]]
        return {
            "loss": float(ce.mean()),
            "correct": int((logits.argmax(1) == y[mask]).sum()),
            "n": len(z),
        }

    critical = np.isin(
        kinds,
        (
            "hold_for_ticket",
            "pending_exact",
            "pending_join",
            "carry_single_source",
            "await_filing",
            "still_solving",
        ),
    )
    decision_weight = np.where(critical[tr], 4.0, 1.0)[:, None] if retention else 1.0
    best = None
    for step in range(1, 161):
        s = x[tr] @ a
        u = s @ b
        t = np.tanh((raw[tr] + u) / cap)
        z = np.column_stack((cap * t, others[tr]))
        prob = np.exp(z - z.max(axis=1, keepdims=True))
        prob /= prob.sum(axis=1, keepdims=True)
        prob[np.arange(len(s)), y[tr]] -= 1
        # Penalize changing ordinary prose and large unnecessary likelihood shifts.
        anchor = np.isin(kinds[tr], ("ordinary", "think_first", "after_private"))[
            :, None
        ]
        penalty = 0.012 if trajectories else 0.05
        if retention:
            penalty = 0.085
        d = (
            decision_weight * prob[:, :2] * (1 - t * t)
            + penalty * u
            + 0.25 * anchor * u
        ) / len(s)
        for j, (p, g) in enumerate(zip((a, b), (x[tr].T @ (d @ b.T), s.T @ d))):
            m[j] = 0.9 * m[j] + 0.1 * g
            v[j] = 0.999 * v[j] + 0.001 * g * g
            p -= (
                0.004
                * (m[j] / (1 - 0.9**step))
                / (np.sqrt(v[j] / (1 - 0.999**step)) + 1e-7)
            )
        if step % 10 == 0:
            for gain in (0.25, 0.5, 0.75) if retention else (0.25, 0.5, 0.75, 1.0):
                if trajectories:
                    score = (
                        sum(
                            evaluate(a, b * gain, splits == key)["loss"]
                            for key in ("validation", "live_validation")
                        )
                        / 2
                    )
                else:
                    score = evaluate(a, b * gain, va)["loss"]
                if retention:
                    score += evaluate(a, b * gain, va & critical)["loss"]
                if best is None or score < best[0]:
                    best = (score, a.copy(), b.copy() * gain, step, gain)
    _, a, b, step, gain = best
    np.savez_compressed(
        out / ("retention-lora.npz" if retention else "action-lora.npz"),
        a=a / scale,
        b=b,
        ids=ids,
        names=np.array(["zap", "read"]),
    )
    results = {
        "rank": 2,
        "rows": ["zap", "read"],
        "short_training_decisions": int((splits == "train").sum() // 2),
        "live_training_states": int((splits == "live_train").sum()),
        "live_validation_states": int((splits == "live_validation").sum()),
        "steps": step,
        "gain": gain,
        "metrics": {},
    }
    for label, mask in (
        ("validation", va),
        ("unseen", splits == "test"),
        *((k, (splits == "test") & (kinds == k)) for k in (*KINDS, "ordinary")),
    ):
        results["metrics"][label] = {
            "base": evaluate(a, b * 0, mask),
            "adapter": evaluate(a, b, mask),
        }
    if retention:
        results["critical_training_states"] = int(sum(tr & critical))
    (out / ("retention-fit.json" if retention else "fit.json")).write_text(
        json.dumps(results, indent=2) + "\n"
    )
    print(json.dumps(results["metrics"]["unseen"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--reuse-features", action="store_true")
    p.add_argument("--trajectories", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.reuse_features:
        features(args.out)
    train(args.out, args.trajectories)

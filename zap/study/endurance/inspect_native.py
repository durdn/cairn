"""Inspect actual message boundaries and intermediate tensors on simulated jobs."""

from pathlib import Path
import json
import mlx.core as mx
from zap.study.recovery.runner import load, DEFAULT
from types import SimpleNamespace
from zap.study.field import rollout
from zap.study.field.office import Office, SYSTEM
from zap.chat import MODEL, THINK, END, EOS, CALL, TEXT

OUT = Path(__file__).resolve().parents[1] / "results/endurance"


def engine():
    return load(SimpleNamespace(model=DEFAULT, prior=rollout.WEB))


def main():
    e = engine()
    model = e.model
    print(
        type(model),
        model.model._visit_order(),
        type(model.lm_head),
        model.lm_head.weight.shape,
    )
    print([(k, v.shape) for k, v in model.lm_head.items() if isinstance(v, mx.array)])
    print(
        model.model.norm.weight.shape,
        model.model.norm.eps,
        model.model.final_input.query.shape,
    )
    t = e.tokenizer
    special = {
        t.encode(k, add_special_tokens=False)[0]: k
        for k in (MODEL, THINK, END, EOS, CALL, TEXT)
    }
    print(special)
    generate = e.generate
    record = []

    def diagnostic(state, previous, anchor, *args, **kw):
        response = generate(state, previous, anchor, *args, **kw)
        ids = response.tokens
        events = [(i, special[k]) for i, k in enumerate(ids) if k in special]
        print(
            "boundaries",
            len(previous),
            anchor,
            t.decode([anchor]),
            len(ids),
            events[:14],
        )
        record.append(
            dict(
                count=len(ids),
                tokens_before=len(previous),
                markers=events,
                anchor=anchor,
            )
        )
        return response

    e.generate = diagnostic
    o = Office(13249, 6, 2)
    rollout.TOKEN_LIMIT = 600
    a = rollout.Agent(e)
    try:
        for i in range(6):
            items = [dict(role="system", content=SYSTEM)] if not i else []
            items.append(dict(role="user", content=o.start()))
            trace = []
            p = rollout.finish(a, o, items, trace)
            print(i, p["exact"], trace[-1]["live"], trace[-1]["retired"])
            if not p["complete"]:
                break
    finally:
        a.session.close()
        o.close()
        (OUT / "boundaries.json").write_text(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()

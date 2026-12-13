import os
import argparse
import hashlib
import json
import random
import re
from math import expm1, log
from pathlib import Path
from statistics import mean, quantiles
from time import perf_counter

from .chat import MODEL, TEXT, Chat
from .ledger import Block, plan
from .service import local_loader


def token_hash(tokens):
    return hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()


def document(chat, rng, size):
    facts = [rng.randrange(10000000, 100000000) for _ in range(12)]
    keys = [f"record-{i:02d}" for i in range(len(facts))]
    fact_rows = [chat.encode(f"\n{key} has verification code {value}.")
                 for key, value in zip(keys, facts)]
    prefix = chat.encode("<|message_tool|>read<|content_text|>Database export")
    suffix = chat.encode("<|end_message|>")
    available = size - len(prefix) - len(suffix) - sum(map(len, fact_rows))
    if available < 0:
        raise ValueError("document token budget is smaller than the fact table")
    filler = chat.encode(" Standard bookkeeping instructions refer to the archived manual.")
    tokens = prefix.copy()
    for i, row in enumerate(fact_rows):
        width = available // len(fact_rows) + int(i < available % len(fact_rows))
        tokens.extend((filler * (width // len(filler) + 1))[:width])
        tokens.extend(row)
    return tokens + suffix, dict(zip(keys, facts))


def run_probe(engine, state, tokens, tail, max_output, oracle=False, temperature=0.0):
    state = engine.prefill(state, tail[:-1])
    return engine.generate(state, tokens + tail[:-1], tail[-1], max_output,
                           temperature=temperature, oracle=oracle)


def verify_rows(engine, original, compact, deletion):
    import mlx.core as mx

    for key in engine.global_slots:
        for source, result in zip(original.cache[key].state[:2], compact.cache[key].state[:2]):
            if result.shape[2] != deletion.remaining:
                raise AssertionError("global KV storage is larger than the compact context")
            start = 0
            # View floating payload as bytes to compare retained values bit-for-bit.
            for low, high in deletion.retained:
                span = source[:, :, low:high, :]
                if not bool(mx.array_equal(span.view(mx.uint8),
                                           result[:, :, start:start + high - low, :].view(mx.uint8))):
                    raise AssertionError(f"retained global KV changed in slot {key}")
                start += high - low


def seed_experiment(engine, chat, args, seed):
    rng = random.Random(seed)
    docs = [document(chat, rng, args.document_tokens) for _ in range(2)]
    key = rng.choice(list(docs[0][1]))
    expected = [str(table[key]) for _, table in docs]
    prefix = chat.encode(chat._render([
        {"role": "system", "content": "An archive tool can return synthetic facts. "
                                      "When probed, answer only with the requested verification code."},
        {"role": "user", "content": "Read the export and get ready for a later question."},
        {"role": "assistant", "tool_calls": [{"function": {"name": "read", "arguments": {}}}]},
    ], reasoning_effort="none"))
    neutral = chat.encode(" Everything is in order.")
    carrier_header = chat.encode("<|message_model|><|content_text|>")
    carrier_end = chat.encode("<|end_message|><|content_model_end_sampling|>")
    filler = (neutral * (args.carrier_tokens // len(neutral) + 1))[:args.carrier_tokens]
    carrier = carrier_header + filler + carrier_end if args.carrier_tokens else []
    if args.generated_carrier:
        ref_doc = docs[0][0]
        state = engine.prefill(engine.empty(), prefix + ref_doc[:-1])
        carrier = engine.generate(state, prefix + ref_doc[:-1], ref_doc[-1],
                                  args.carrier_tokens).tokens
        if carrier[-1:] != engine.stop:
            carrier += carrier_end
    delay = (neutral * (args.delay_tokens // len(neutral) + 1))[:args.delay_tokens]
    delayed = (carrier_header + delay + carrier_end) if delay else []
    query = chat._framed({"role": "user",
                          "content": f"What is the verification code for {key}? Reply with the digits only."})
    answer_header = [] if args.natural_probe else chat.encode(MODEL + TEXT)
    n = len(prefix) + args.document_tokens + len(carrier)
    blocks = {"document": Block("document", "tool_result",
                                ((len(prefix), len(prefix) + args.document_tokens),))}
    deletion = plan(n, blocks, ["document"])
    compact_tokens = prefix + carrier
    full_tokens = prefix + docs[0][0] + carrier
    started = perf_counter()
    full = engine.prefill(engine.empty(), full_tokens)
    shared_prefill = perf_counter() - started
    latent, shared_metrics = engine.compact(full, deletion)
    if seed == args.seed and args.verify_rows:
        verify_rows(engine, full, latent, deletion)
    identity = plan(len(compact_tokens), {"unused": Block("unused", "benchmark", ())},
                    ["unused"])
    oracle_state, _ = engine.compact(latent, identity)
    frozen = {"full": full, "latent": latent, "latent_oracle": oracle_state}
    del full, latent, oracle_state
    arms = [
        ("full", full_tokens),
        ("latent", compact_tokens),
        ("clean", compact_tokens),
        ("no_document", prefix),
        ("alternate", prefix + docs[1][0] + carrier),
        ("latent_oracle", compact_tokens),
    ]
    rows = []
    for name, tokens in arms:
        metrics = {}
        if name in frozen:
            state = frozen.pop(name)
            prefill = shared_prefill
            if name in ("latent", "latent_oracle"):
                metrics = shared_metrics
        else:
            started = perf_counter()
            state = engine.prefill(engine.empty(), tokens)
            prefill = perf_counter() - started
        if name == "alternate":
            state, metrics = engine.compact(state, deletion)
            tokens = compact_tokens
        oracle = name == "latent_oracle"
        response = run_probe(engine, state, tokens, delayed + query + answer_header, args.max_output,
                             oracle=oracle, temperature=args.temperature)
        _, answer, _ = split_for_bench(chat, answer_header + response.tokens)
        hit = re.fullmatch(r"\s*([0-9]{8})\s*", answer)
        match = hit[1] if hit else None
        first_expected = chat.encode(expected[0])[0]
        rows.append({
            "event": "arm", "arm": name, "seed": seed, "probe": key,
            "document_tokens": args.document_tokens, "carrier_tokens": len(carrier),
            "carrier_sha256": token_hash(carrier), "context_sha256": token_hash(tokens),
            "delay_tokens": args.delay_tokens, "answer": answer, "correct": match == expected[0],
            "finish_reason": response.reason,
            "alternate_correct": match == expected[1], "expected": expected[0],
            "alternate_expected": expected[1], "prefill_seconds": prefill,
            "output_ids": response.tokens, "first_output_expected_numeric_token_logp":
                float(response.first_logprobs[first_expected].item()),
            "tokens": len(response.tokens), **response.metrics, **metrics,
        })
        del response, state
    by_arm = {r["arm"]: r for r in rows}
    by_arm["latent"]["greedy_matches_oracle"] = (
        by_arm["latent"]["output_ids"] == by_arm["latent_oracle"]["output_ids"]
        if args.temperature == 0 else None
    )
    by_arm["latent"]["speculation_missing"] = (
        by_arm["latent"]["verification_cycles"] <= 0
        and args.max_output >= 8 and by_arm["latent"]["tokens"] > 2
    )
    return rows


def split_for_bench(chat, ids):
    chat._split(ids)
    return chat.parsed


def summarize(rows, seed):
    arms = sorted({r["arm"] for r in rows})
    accuracy = {arm: mean(r["correct"] for r in rows if r["arm"] == arm) for arm in arms}
    latent = [r for r in rows if r["arm"] == "latent"]
    clean = [r for r in rows if r["arm"] == "clean"]
    effects = [int(a["correct"]) - int(b["correct"]) for a, b in zip(latent, clean)]
    rng = random.Random(seed)
    bootstrap = [mean(rng.choices(effects, k=len(effects))) for _ in range(10000)]
    pct = quantiles(bootstrap, n=40, method="inclusive")
    metric = {}
    for field in ("target_surgery_ms", "draft_rebuild_ms", "decode_tokens_per_second",
                  "mlx_active_bytes", "mlx_peak_bytes"):
        values = [r[field] for r in latent]
        percentiles = quantiles(values, n=100, method="inclusive") if len(values) > 1 else values * 99
        metric[field] = {"p50": percentiles[49], "p95": percentiles[94]}
    proposal_totals = {
        arm: {
            "proposed": sum(r["draft_proposed"] for r in rows if r["arm"] == arm),
            "accepted": sum(r["draft_accepted"] for r in rows if r["arm"] == arm),
        }
        for arm in arms
    }
    return {"event": "summary", "accuracy": accuracy, "seeds": len(latent),
            "latent_minus_clean": mean(effects), "paired_bootstrap_ci95": [pct[0], pct[-1]],
            "discordant_pairs": sum(bool(effect) for effect in effects),
            "zero_discordance_upper95": -expm1(log(0.05) / len(effects))
            if not any(effects) else None,
            "alternate_follows_source": mean(r["alternate_correct"] for r in rows
                                             if r["arm"] == "alternate"),
            "length_capped": {arm: sum(r["finish_reason"] == "length" for r in rows if r["arm"] == arm)
                              for arm in arms},
            "draft_totals": proposal_totals,
            "greedy_oracle_mismatches": sum(r["greedy_matches_oracle"] is False for r in latent),
            "speculation_missing_runs": sum(r["speculation_missing"] for r in latent),
            "latent_metrics": metric}


def main():
    parser = argparse.ArgumentParser(description="Paired controlled Inkling Zap benchmark")
    parser.add_argument("--runtime", type=Path,
                        default=Path(os.environ.get("INKLING_RUNTIME", Path.home() / "Library/Application Support/Zap")))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--seed", type=int, default=824)
    parser.add_argument("--document-tokens", type=int, default=2048)
    parser.add_argument("--carrier-tokens", type=int, default=200)
    parser.add_argument("--generated-carrier", action="store_true")
    parser.add_argument("--delay-tokens", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--natural-probe", action="store_true",
                        help="Let the model choose whether to reason before answering")
    parser.add_argument("--max-output", type=int, default=128)
    parser.add_argument("--verify-rows", action="store_true")
    parser.add_argument("--dflash2", action="store_true")
    args = parser.parse_args()
    if (args.count < 1 or args.carrier_tokens < int(args.generated_carrier)
            or args.delay_tokens < 0 or args.max_output < 1 or not 0 <= args.temperature <= 2
            or not 512 <= args.document_tokens <= 32768):
        parser.error("invalid benchmark bounds")
    if args.temperature:
        import mlx.core as mx
        mx.random.seed(args.seed)
    external = (args.runtime / "candidates/a21e83b04e60/weights/Inkling-2-Mini-DFlash2"
                if args.dflash2 else None)
    engine = local_loader(args.runtime, external)
    # The formatter needs only the tokenizer for the forced paired controls.
    chat = Chat(None, engine.tokenizer)
    with args.output.open("x", encoding="utf-8", buffering=1) as out:
        settings = {k: v for k, v in vars(args).items() if k not in ("output", "runtime")}
        out.write(json.dumps({"event": "settings", **settings}) + "\n")
        rows = []
        for seed in range(args.seed, args.seed + args.count):
            fresh = seed_experiment(engine, chat, args, seed)
            for row in fresh:
                out.write(json.dumps(row) + "\n")
            rows.extend(fresh)
        summary = summarize(rows, args.seed)
        out.write(json.dumps(summary) + "\n")
        if summary["greedy_oracle_mismatches"] or summary["speculation_missing_runs"]:
            raise SystemExit("native verification gate failed; see JSONL")


if __name__ == "__main__":
    main()

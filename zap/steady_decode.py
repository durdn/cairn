import os
import argparse
import json
from pathlib import Path
from random import Random
from statistics import median

from .benchmark import document, run_probe, token_hash
from .chat import MODEL, TEXT, Chat
from .ledger import Block, plan
from .service import local_loader

SEEDS = (824, 825, 826)
OUTPUT_TOKENS = 256


def main():
    parser = argparse.ArgumentParser(description="Compare warmed full and post-zap decode")
    parser.add_argument("--runtime", type=Path,
                        default=Path(os.environ.get("INKLING_RUNTIME", Path.home() / "Library/Application Support/Zap")))
    parser.add_argument("--scaffold", action="store_true",
                        help="Prefill identical answer tokens for a matched repetitive workload")
    args = parser.parse_args()
    engine = local_loader(args.runtime, None)
    chat = Chat(None, engine.tokenizer)
    prefix = chat.encode(chat._render([
        {"role": "system", "content": "Output exactly what the user requests."},
        {"role": "user", "content": "Read the archive for later."},
    ], reasoning_effort="none"))
    carrier = chat.encode(
        "<|message_model|><|content_text|>Archive received.<|end_message|><|content_model_end_sampling|>"
    )
    query = chat._framed({"role": "user", "content": (
        "Output the word apple 1,024 times separated by a single space. "
        "Keep repeating it until you reach 1,024 copies. Use no numbers or explanation."
    )}) + chat.encode(MODEL + TEXT)
    if args.scaffold:
        query += chat.encode("apple" + " apple" * 63)
    run_probe(engine, engine.empty(), [], query, OUTPUT_TOKENS // 2)

    rows = []
    for seed in SEEDS:
        doc, _ = document(chat, Random(seed), 2048)
        full_ids = prefix + doc + carrier
        active_ids = prefix + carrier
        full = engine.prefill(engine.empty(), full_ids)
        block = Block("doc", "tool_result", ((len(prefix), len(prefix) + len(doc)),))
        latent, _ = engine.compact(full, plan(len(full_ids), {"doc": block}, ["doc"]))
        arms = [("full", full, full_ids), ("latent", latent, active_ids)]
        if seed % 2:
            arms.reverse()
        for arm, state, ids in arms:
            output = run_probe(engine, state, ids, query, OUTPUT_TOKENS)
            row = {"event": "steady_decode", "arm": arm, "seed": seed,
                   "output_tokens": len(output.tokens), "output_sha256": token_hash(output.tokens),
                   **output.metrics}
            rows.append(row)
            print(json.dumps(row), flush=True)
        del output, state, arms, latent, full

    speeds = {arm: median(r["decode_tokens_per_second"] for r in rows if r["arm"] == arm)
              for arm in ("full", "latent")}
    identical = sum(
        len({r["output_sha256"] for r in rows if r["seed"] == seed}) == 1 for seed in SEEDS
    )
    print(json.dumps({"event": "steady_decode_summary", "median_decode_tokens_per_second": speeds,
                      "scaffold": args.scaffold,
                      "latent_to_full_ratio": speeds["latent"] / speeds["full"],
                      "identical_output_trials": identical,
                      "min_output_tokens": min(r["output_tokens"] for r in rows)}), flush=True)


if __name__ == "__main__":
    main()

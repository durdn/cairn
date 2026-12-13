"""Cross-check token pressure in the frozen 27-task Pi benchmark, using usage only."""
import argparse
import json
from pathlib import Path
from statistics import median


def measure(sessions, scores):
    if sessions.name != "sessions" or sessions.parent.name != "pi-fixture":
        raise ValueError("Use the overnight benchmark's pi-fixture/sessions directory")
    reference = json.loads(scores.read_text(encoding="utf-8"))
    if reference["task_set_sha256"] != "decd6470abb0" or len(reference["tasks"]) != 27:
        raise ValueError("Expected the frozen 27-task study")
    by_usage = {}
    for key, row in reference["tasks"].items():
        signature = tuple(row[k] for k in ("turns", "peak_input", "total_input", "cache_read", "output"))
        by_usage[signature] = key
    found = {}
    for path in sessions.rglob("*.jsonl"):
        sizes, cached, generated = [], 0, 0
        with path.open(encoding="utf-8") as file:
            for line in file:
                msg = json.loads(line).get("message", {})
                if msg.get("role") != "assistant":
                    continue
                if (msg["provider"] + "/" + msg["model"] != reference["model"]
                        or msg["thinkingLevel"] != reference["effort"]):
                    raise ValueError("Unexpected provider, model or effort")
                usage = msg["usage"]
                sizes.append(usage["input"] + usage["cacheRead"] + usage["cacheWrite"])
                cached += usage["cacheRead"]
                generated += usage["output"]
        if not sizes:
            continue
        key = by_usage.get((len(sizes), max(sizes), sum(sizes), cached, generated))
        if key is not None:
            if key in found:
                raise ValueError("Duplicate session")
            found[key] = sizes
    if found.keys() != reference["tasks"].keys():
        raise ValueError("Missing or ambiguous sessions")
    observations = []
    for threshold in (8192, 32768, 65536, 131072):
        matches = {k: v for k, v in found.items() if max(v) > threshold}
        rows = [reference["tasks"][k] for k in matches]
        observations.append(dict(
            threshold=threshold, sessions=len(matches), passed=sum(r["passed"] for r in rows),
            timeouts=sum(r["agent_timeout"] for r in rows), sol_passed=sum(r["sol_passed"] for r in rows),
            first_turn_median=median(next(i for i, size in enumerate(v, 1) if size > threshold)
                                     for v in matches.values()),
            turns_over=sum(size > threshold for v in matches.values() for size in v)))
    return dict(total_turns=sum(map(len, found.values())), thresholds=observations)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sessions", type=Path)
    parser.add_argument("--scores", type=Path, default=Path(__file__).resolve().parents[2] /
                        "imagestream/research/qwen4-agentic.json")
    args = parser.parse_args()
    print(json.dumps(measure(args.sessions.resolve(), args.scores), indent=2))

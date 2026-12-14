"""Paired patch outcomes. Historical profiles are descriptive comparisons only."""
from collections import Counter
from math import comb
from statistics import median

from pairs_verify import SMH, check_grade, digest, duration, read, require, sha


PI_SHA = "28602ecca961b4409caeba2b403aed9a298bbf18f159df62ecb01cb6e63c789d"
PI = "Pi Qwen4 256K low"
SOL = "Codex Sol 6.2 medium"


def historical(scores, results, tasks):
    """Freeze only outcomes and timings. Never copy grader logs into the plan."""
    require(sha(scores.read_text(encoding="utf-8").encode()) == PI_SHA, "expected Imagestream 1142a7b scores")
    old = read(scores)
    tiers = {t["id"]: t["tier"] for t in tasks}
    require(old["task_set_sha256"] == digest(old["tasks"]) == SMH
            and {k: v["tier"] for k, v in old["tasks"].items()} == tiers, "different Pi cohort")
    profiles = {PI: {}, SOL: {}}
    peak = {}
    for tid, row in old["tasks"].items():
        peak[tid] = row["peak_input"]
        for name, prefix in ((PI, ""), (SOL, "sol_")):
            timeout = row["sol_timeout" if prefix else "agent_timeout"]
            profiles[name][tid] = dict(passed=row[prefix + "passed"], timeout=timeout,
                                       seconds=row[prefix + "seconds"])
    skipped = []
    for path in sorted(results.glob("core-*/run.json")):
        try:
            data = read(path)
            rows = data["results"]
            require(data["adapter"] == "aw" and data["bounded_mode"] == "agentic_aw"
                    and data["task_count"] == len(rows) == 44
                    and digest(r["task_id"] for r in rows) == data["task_set_sha256"] == "e764d171846c",
                    "not a complete hosted core run")
            group = {}
            for row in rows:
                if row["track"] != "agentic" or row["tier"] not in ("S", "M", "H"):
                    continue
                tid = row["task_id"]
                require(tiers[tid] == row["tier"] and row["grade_timed_out"] is False
                        and type(row["agent_timed_out"]) is bool, "incompatible hosted result")
                check_grade(row)
                group[tid] = dict(passed=row["passed"], timeout=row["agent_timed_out"],
                                  seconds=duration(row["elapsed_s"]))
            require(group.keys() == tiers.keys(), "different hosted cohort")
            name = f'{data["harness"]} {data["model"]} {data["effort"]}'
            if name == "codex gpt-6.2-sol medium":
                require(profiles[SOL] == group, "different historical Sol scores")
            else:
                require(name not in profiles, "duplicate profile")
                profiles[name] = group
        except (ValueError, KeyError, TypeError, OSError):
            skipped.append(path.parent.name)
    return dict(peak_input=peak, profiles=profiles, skipped=skipped)


def paired(a, b):
    require(a.keys() == b.keys(), "unmatched tasks")
    wins = [i for i in a if b[i] and not a[i]]
    losses = [i for i in a if a[i] and not b[i]]
    n = len(wins) + len(losses)
    tail = sum(comb(n, k) for k in range(min(len(wins), len(losses)) + 1))
    return dict(n=len(a), both=sum(a[i] and b[i] for i in a), neither=sum(not a[i] and not b[i] for i in a),
                a_only=len(losses), b_only=len(wins), wins=wins, regressions=losses,
                net=(len(wins) - len(losses)) / len(a) if a else None,
                sign_p=min(1., 2 * tail / 2**n))


def outcomes(group):
    rows = list(group.values())
    return dict(passes=sum(r["passed"] for r in rows), timeouts=sum(r["timeout"] for r in rows),
                passes_at_timeout=sum(r["passed"] and r["timeout"] for r in rows),
                timely=sum(r["passed"] and not r["timeout"] for r in rows),
                median_s=median(r["seconds"] for r in rows) if rows else None)


def compare(pairs, history):
    peak = history["peak_input"]
    groups = {"all": list(pairs), "long": [i for i in pairs if peak[i] > 65536],
              "short": [i for i in pairs if peak[i] <= 65536], "extreme": [i for i in pairs if peak[i] > 131072]}
    results = {}
    for name, ids in groups.items():
        a, b = ({i: pairs[i][arm] for i in ids} for arm in "AB")
        historical_rows = {label: outcomes({i: rows[i] for i in ids})
                           for label, rows in history["profiles"].items()}
        metrics = {}
        for key in ("seconds", "first_patch_s", "fresh", "reused", "generated", "peak_live", "final_live",
                    "model_cuts", "host_cuts", "retired", "edit_ms", "repeat_reads", "prompt_ms", "decode_ms",
                    "reasoning", "answer_tokens", "forced_closes", "continuations", "shell_results",
                    "repeated_shell_results", "longest_cycle_calls", "peak_protected_at_edit"):
            matched = [(a[i][key], b[i][key]) for i in ids
                       if a[i].get(key) is not None and b[i].get(key) is not None]
            if matched:
                x, y = zip(*matched)
                metrics[key] = dict(n=len(x), A=median(x), B=median(y), delta=median(v-u for u, v in matched))
        def passes(rows, timely=False):
            return {i: r["passed"] and not (timely and r["timeout"]) for i, r in rows.items()}
        results[name] = dict(patches=paired(passes(a), passes(b)), timely=paired(passes(a, True), passes(b, True)),
                             A=outcomes(a), B=outcomes(b), historical=historical_rows, matched_medians=metrics,
                             edited_b=[i for i in ids if b[i]["retired"] > 0])
    return dict(groups=results, extreme=groups["extreme"], history_skipped=history["skipped"],
                terminations={arm: dict(Counter(r[arm]["reason"] for r in pairs.values())) for arm in "AB"},
                attempts=pairs)


def markdown(report):
    settings = report["settings"]
    lines = ["# Cairn paired repository patches", "",
             f'**{report["status"]}** · {report["completed"]} pairs · digest {report["digest"]} · '
             f'next {report["next"] or "none"}', "",
             f'Thinking {settings["pi"]["defaultThinkingLevel"]} · '
             f'{settings.get("reasoning_budget", 0):,} reasoning tokens within {settings["max_tokens"]:,} total.', "",
             f'Medium passes {report["medium"]}. Hard requires 3/10 in each arm. '
             'A keeps full history. B uses confirmation and host fallback.', "",
             "Groups use historical Pi peak input. Long exceeds 65,536 tokens. Extreme exceeds 131,072.", "",
             "| Cohort | n | Both | A only | B only | Neither | Net | Two-sided sign p |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, group in report["groups"].items():
        for key in ("patches", "timely"):
            r = group[key]
            if r["n"]:
                lines.append(f'| {name} {key} | {r["n"]} | {r["both"]} | {r["a_only"]} | {r["b_only"]} | '
                             f'{r["neither"]} | {r["net"]:+.1%} | {r["sign_p"]:.5g} |')
    total = report["groups"]["all"]
    for key in ("wins", "regressions"):
        lines += ["", f'B {key} · {", ".join(total["patches"][key]) or "none"}']
    lines += ["", f'B edited live KV on {len(total["edited_b"])} pairs. '
              "All verified pairs count, including those without edits.", "",
              "## Historical context", "",
              "Same task IDs. Different models, harnesses or decoding settings. Hosted core scores use saved "
              "grades. Only A and B enter the paired test.", "",
              "| Profile | Pass | Timely | Pass at timeout | Timeouts | Median s | Long pass |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for name in ("A", "B", *total["historical"]):
        long = report["groups"]["long"]
        r, l = (g[name] if name in ("A", "B") else g["historical"][name] for g in (total, long))
        lines.append(f'| {name} | {r["passes"]}/{report["completed"]} | {r["timely"]} | {r["passes_at_timeout"]} '
                     f'| {r["timeouts"]} | {r["median_s"]} | {l["passes"]}/{long["patches"]["n"]} |')
    lines += ["", "## Matched medians", "", "| Metric | n | A | B | Median B - A |", "|---|---:|---:|---:|---:|"]
    for key, r in total["matched_medians"].items():
        lines.append(f'| {key} | {r["n"]} | {r["A"]:.3f} | {r["B"]:.3f} | {r["delta"]:.3f} |')
    lines += ["", "First patch measures the first successful Pi edit or write since session start. "
              "Shell edits may be missed.", "", "## Task outcomes", "",
              "| Task | Order | A | B | B retired |", "|---|---|---|---|---:|"]
    for tid, r in report["attempts"].items():
        label = tid + (" (extreme)" if tid in report["extreme"] else "")
        a, b = (("pass" if r[k]["passed"] else "fail") + " / " + r[k]["reason"] for k in "AB")
        lines.append(f'| {label} | {r["order"]} | {a} | {b} | {r["B"]["retired"]} |')
    return "\n".join(lines)

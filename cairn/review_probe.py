"""One bounded Zap coverage probe. No event or session text leaves this process."""
from collections import Counter
import ctypes
import json
import os
from pathlib import Path
import statistics
import subprocess
import time

KINDS = ("allwhen/aw_agent_brief_issued", "allwhen/aw_agent_completed",
         "allwhen/aw_agent_result_checked", "allwhen/aw_verdict",
         "response_item/message", "collector_gap", "allwhen_unresolved")
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def query(cursor=None, costs=None):
    cmd = ["harlan", "query", "--repo", ".", "--view", "events", "--limit", "100"]
    for k in KINDS:
        cmd.extend(["--kind", k])
    if cursor:
        cmd.extend(["--cursor", json.dumps(cursor, separators=(",", ":"))])
    with subprocess.Popen(cmd, cwd=Path(__file__).resolve().parents[1], stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, creationflags=NO_WINDOW) as p:
        try:
            stdout, _ = p.communicate(timeout=15)
        except subprocess.TimeoutExpired:
            p.kill()
            p.communicate()
            raise
        if p.returncode:
            raise RuntimeError("Harlan query rejected. Discard sample and recheck scope.")
        if costs is not None and os.name == "nt":
            times = [ctypes.c_ulonglong() for _ in range(4)]
            if ctypes.windll.kernel32.GetProcessTimes(ctypes.c_void_p(int(p._handle)),
                                                     *(ctypes.byref(t) for t in times)):
                costs.append((times[2].value + times[3].value) / 10000)
    page = json.loads(stdout)
    token = page["cursor"]
    if (token["scope"] != {"Project": "zap"} or
        (cursor and any(cursor[k] != token[k] for k in ("generation", "attribution_version")))):
        raise ValueError("Scope changed")
    return page


def coverage(rows):
    counts, issued, seen = Counter(), {}, set()
    for row in rows:
        obs = row["observation"]
        kind = obs["kind"]
        if row["resolution"]["project"] != "zap" or kind not in KINDS:
            raise ValueError("Unexpected scope or filter")
        counts[kind] += 1
        if kind == "response_item/message":
            for k in ("prompt", "text_head"):
                counts[k] += int(isinstance(obs["metadata"].get(k), str))
            continue
        if not kind.startswith("allwhen/"):
            continue
        m = obs["metadata"]
        e = m["event"]
        instance, uid = obs["session"], m["event_id"]
        brief = kind == KINDS[0]
        link = uid if brief else e.get("issuance_event_id")
        key = (instance, link, e.get("request_id"))
        if (m.get("schema") != 1 or m.get("admission") or instance != m.get("instance")
                or kind != "allwhen/" + e["kind"]
                or not all(isinstance(s, str) and s for s in (*key, uid))):
            counts["invalid"] += 1
            continue
        if (instance, uid) in seen:
            counts["repeat"] += 1
            continue
        seen.add((instance, uid))
        if brief:
            issued[key] = {"state": "issued"}
            counts["brief_intent"] += int(bool(e.get("intent")))
            continue
        state = issued.get(key)
        child = e.get("session")
        if not state or not child or child != state.setdefault("child", child):
            counts["unlinked"] += 1
            continue
        if kind == KINDS[3]:
            if e.get("judge") in ("leader", "owner") and e.get("verdict") in ("partial", "failure", "success"):
                state["state"] = e["verdict"]
                counts[e["verdict"]] += 1
            elif e.get("verdict") == "unrecorded" and state["state"] == "issued":
                state["state"] = "unrecorded"
                counts["unrecorded"] += 1
        elif kind == KINDS[2] and e.get("result_observed") is True and e.get("result_text_available") is True:
            counts["linked_answer"] += 1
            if state["state"] == "unrecorded":
                counts["answer_after_unrecorded"] += 1
                state["state"] = "late"
    return counts


def main():
    start = time.perf_counter()
    page = query()
    first = time.perf_counter() - start
    counts = coverage(page["evidence"])
    # Bound this diagnostic even on a busy store. No ongoing subscription.
    times, costs = [], []
    if len(page["evidence"]) < 100:
        for _ in range(12):
            start = time.perf_counter()
            page = query(page["cursor"], costs)
            if page["evidence"]:
                costs = costs[:len(times)]
                break
            times.append((time.perf_counter() - start) * 1000)
    print(json.dumps(dict(counts=counts, first_ms=round(first*1000, 2), empty_polls=len(times),
                          mean_child_cpu_ms=round(statistics.mean(costs), 2) if costs else None,
                          median_ms=round(statistics.median(times), 2) if times else None)))


if __name__ == "__main__":
    main()

"""Offline evidence checks for one zebench / Pi / Cairn invocation."""
from datetime import datetime
import hashlib
import json
import math

from stalls import tool_stalls


ARMS = {"A": ("cairn/qwen4-off", "off"), "B": ("cairn/qwen4-zap", "confirm")}
CONTEXT, TARGET = 262144, 32768
SM, SMH = "f65a601b0877", "decd6470abb0"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(ids):
    ids = list(ids)
    require(len(set(ids)) == len(ids), "duplicate task")
    return sha("\n".join(sorted(ids)).encode())[:12]


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    with path.open(encoding="utf-8") as file:
        for line in file:
            yield json.loads(line)


def duration(value):
    require(type(value) in (float, int) and math.isfinite(value) and value >= 0, "invalid duration")
    return value


def check_grade(row):
    require(not row.get("grader_error") and not row.get("error")
            and not row.get("grade_timed_out", row.get("timed_out"))
            and type(row["returncode"]) is int and row["passed"] is (row["returncode"] == 0),
            "inspect grading failure or timeout")


def check_low(turn, opening=False):
    """Reconcile the physical APPENDs with one Pi completion, including a forced close."""
    parts = turn["parts"]
    n = turn["reasoning"]
    forced = turn["forced_close"]
    require(turn["cap"] == 16384 and turn["budget"] == 4096 and turn["prefilled"] is opening
            and type(n) is int and 0 <= n <= 4096 and type(forced) is bool
            and len(parts) in (1, 2), "invalid thinking budget")
    first = parts[0]
    require(first["cap"] == (16384 if opening else 4096)
            and first["read"] == turn["read"] and first["reused"] == turn["reused"]
            and (n == 0 if opening else n < first["generated"] or forced)
            and (not forced or n == 4096)
            and (len(parts) == 2) == (not opening and first["finish"] == "length")
            and (not forced or len(parts) == 2), "invalid thinking boundary")
    for p in parts:
        require(all(type(p[k]) is int for k in ("read", "generated", "live", "reused", "cap"))
                and 0 < p["generated"] <= p["cap"] and p["finish"] in ("stop", "length")
                and (p["finish"] != "length" or p["generated"] == p["cap"])
                and p["live"] == p["reused"] + p["read"] + p["generated"] - 1, "invalid low append")
    if len(parts) == 2:
        second = parts[1]
        require(second["reused"] == first["live"] and second["read"] == 1 + forced
                and second["cap"] == 16384 - 4096 - forced, "invalid low continuation")
    require(turn["generated"] == sum(p["generated"] for p in parts) + forced
            and turn["finish"] == parts[-1]["finish"] and turn["live"] == parts[-1]["live"]
            and all(turn[k] == sum(duration(p[k]) for p in parts) for k in ("prompt_ms", "decode_ms")),
            "inconsistent low totals")
    return len(parts)


def check_ranges(event, through):
    """Rebuild the approved cut from the recorded whole-group eligibility snapshot."""
    groups = event["groups"]
    require(groups and not groups[0][2] and not groups[-1][2]
            and 0 < event["pending"] < groups[-1][1], "unprotected prefix or pending tail")
    offset = removed = protected = 0
    expected = []
    incoming = event["incoming"] if event["source"] == "silent" else 0
    done = False
    previous = ""
    for handle, size, eligible in groups:
        require(type(size) is int and size > 0 and size % 4 == 0 and type(eligible) is bool
                and handle > previous, "invalid group ledger")
        previous = handle
        if not eligible:
            protected += size
        elif not done:
            if expected and expected[-1][1] == offset:
                expected[-1][1] += size
            else:
                expected.append([offset, offset + size])
            removed += size
            done = (handle == through if event["source"] == "model" else
                    event["before"] + incoming - removed <= TARGET * 2 // 3)
        offset += size
    require(offset - event["pending"] == event["before"] and expected == event["spans"]
            and (done or event["source"] in ("host", "silent")) and event["before"] - removed == event["after"]
            and event["mapped_before"] >= event["mapped_after"] > 0, "unauthorized edit or group split")
    return protected - event["pending"]


def trace_stats(events, mode, engine, interrupted, effort="off", *, gate=False, pilot=None):
    events = iter(events)
    start = next(events, {})
    require(start.get("pilot") == pilot, "wrong or unexpected pilot")
    require(effort in ("off", "low") and start.get("effort", "off") == effort
            and start.get("reasoning_budget", 0) == (4096 if effort == "low" else 0),
            "wrong engine effort or budget")
    require(start.get("event") == "start" and start["mode"] == mode and start["engine_sha256"] == engine
            and start["context"] == CONTEXT and start["target"] == TARGET
            and type(start["pid"]) is int and start["pid"] > 0, "wrong or missing engine receipt")
    if "args" in start:
        args = start["args"]
        for flag, value in (("--max-context", str(CONTEXT)), ("--kv", "int8"), ("--spec", "0"),
                            ("--max-running", "1"), ("--suffix-draft", "0")):
            require(args.count(flag) == 1 and args[args.index(flag) + 1] == value, "wrong engine arguments")
        require(args[args.index("--model") + 1].endswith("Qwen4-35B-A3B-NVFP4.basalt")
                and start["seed"] == 42 and bool(start["policy"]) == (mode == "confirm"), "unexpected policy")
    live = rev = 0
    decision = None
    stats = dict(turns=0, fresh=0, reused=0, generated=0, peak_live=0, retired=0,
                 model_cuts=0, host_cuts=0, edit_ms=0, repeat_reads=0, write_proposals=0,
                 prompt_ms=0, decode_ms=0, over_target=0, first_write_turn=None, finish=None,
                 pressure=0, private_turns=0, retries=0, first_write_s=None)
    closed = error = context = False
    if effort == "low":
        stats.update(reasoning=0, forced_closes=0, continuations=0, answer_tokens=0, peak_protected_at_edit=0)
    if mode == "silent":
        require(effort == "low" and (gate or pilot == "silent"), "unexpected silent policy")
        stats.update(silent_cuts=0)
    projected = incoming = None
    through = None
    last = None
    for event in events:
        kind = event["event"]
        require(not closed, "events after close")
        if kind in ("error", "close"):
            reason = event["reason"].lower()
            context |= reason == "context_full" or reason.startswith(("no room for this turn", "context exhausted"))
            error |= kind == "error"
            closed = kind == "close"
            continue
        if kind == "retry":
            require(event["rev"] == rev, "retry changed engine state")
            stats["retries"] += 1
            continue
        if kind == "pressure":
            require(event["projected"] > TARGET, "invalid target crossing")
            stats["pressure"] += 1
            projected = event["projected"]
            continue
        if kind == "warning":
            require(pilot == "guard" and 1 <= event["period"] <= 8 and event["tokens"] > 0,
                    "invalid repetition warning")
            continue
        if kind in ("decision", "declined"):
            require(mode == "confirm", "control decision")
            if effort == "low" and kind == "decision":
                require(last == "private" and type(event["accepted"]) is bool, "missing private decision")
                through = event["through"]
                last = "decision"
            decision = event.get("accepted")
            continue
        if kind == "turn" and effort == "low" and not event["private"]:
            extra = check_low(event, gate and rev == 0) - 1
            stats["continuations"] += extra
            stats["reasoning"] += event["reasoning"]
            stats["forced_closes"] += event["forced_close"]
            stats["answer_tokens"] += event["generated"] - event["reasoning"] - int(not event["prefilled"])
            rev += extra
        elif kind == "turn":
            require("parts" not in event and "reasoning" not in event and
                    (not event.get("private") or event["generated"] == 1), "unexpected reasoning or decision")
        rev += 1
        require(not error and type(event["rev"]) is int and event["rev"] == rev, "revision gap or retry")
        if kind == "turn":
            if incoming is not None:
                require(event["read"] == incoming, "silent edit changed the incoming suffix")
                incoming = None
            projected = None
            decision = None
            last = "private" if event.get("private") else "public"
            require(all(type(event[k]) is int for k in ("reused", "read", "generated", "live", "repeat_reads"))
                    and event["reused"] == live and event["read"] > 0 and event["generated"] > 0
                    and event["repeat_reads"] >= 0 and type(event["write"]) is bool, "turn or prefix mismatch")
            # The last generated token remains pending until the next append.
            live += event["read"] + event["generated"] - 1
            require(live == event["live"] < CONTEXT, "live token mismatch")
            stats["turns"] += 1
            require(not event.get("private") or mode == "confirm", "private control turn")
            stats["private_turns"] += bool(event.get("private"))
            stats["peak_live"] = max(stats["peak_live"], live)
            stats["over_target"] += live > TARGET
            stats["fresh"] += event["read"]
            for k in ("generated", "reused", "repeat_reads", "prompt_ms", "decode_ms"):
                stats[k] += duration(event[k])
            if event["write"]:
                if not stats["write_proposals"]:
                    stats["first_write_s"] = event.get("seconds")
                stats["write_proposals"] += 1
                stats["first_write_turn"] = stats["first_write_turn"] or stats["turns"]
            stats["finish"] = event["finish"]
        elif kind == "edit":
            after = event["after"]
            if mode == "silent":
                incoming = event["incoming"]
                require(event["source"] == "silent" and type(incoming) is int and incoming > 0
                        and projected == live + incoming and last == "public", "unjustified silent edit")
            else:
                require(mode == "confirm" and event["source"] in ("model", "host"), "unexpected KV policy")
            if effort == "low":
                require(mode == "silent" or (last == "decision" and decision is not None), "missing edit decision")
                stats["peak_protected_at_edit"] = max(stats["peak_protected_at_edit"], check_ranges(event, through))
                last = "edit"
            require(type(after) is int and live == event["before"] > after > 0
                    and (live - after) % 4 == 0, "invalid KV edit")
            if decision is not None:
                require(decision is (event["source"] == "model"), "decision and edit disagree")
            require(event["source"] != "host" or live > TARGET * 5 // 4, "premature host fallback")
            decision = None
            stats[event["source"] + "_cuts"] += 1
            stats["retired"] += live - after
            stats["edit_ms"] += duration(event["ms"])
            live = after
        else:
            raise ValueError("unexpected worker event")
    require(stats["turns"] or interrupted or context, "no completed generation")
    require(last != "edit" or interrupted, "missing append after edit")
    require(closed or interrupted, "missing worker shutdown")
    require(not error or context or interrupted, "inspect worker error before scoring")
    return dict(stats, final_live=live, pid=start["pid"], worker_pid=start.get("worker_pid"),
                closed=closed, worker_error=error,
                context_exhausted=context)


def verify_gate(directory, engine, effort="off", *, silent=False):
    evidence = {}
    for mode in (("off", "confirm", "silent") if silent else ("off", "confirm")):
        path = directory / mode / "trace.jsonl"
        events = list(lines(path))
        end = events.pop()
        require(end["event"] == "verified" and end["writes"] == 1, "unverified synthetic gate")
        stats = trace_stats([*events, dict(event="close", reason="normal")], mode, engine, False, effort, gate=True)
        cuts = stats["host_cuts"] + stats["model_cuts"] + stats.get("silent_cuts", 0)
        require(stats["retired"] == end["retired"] and (cuts > 0) == (mode != "off")
                and end["rev"] == stats["turns"] + cuts + stats.get("continuations", 0) and stats["retries"] >= 1
                and stats["write_proposals"] == 1 and events[-1]["event"] == "turn",
                "synthetic gate failed")
        evidence[mode] = sha(path.read_bytes())
    return evidence


def session_stats(path, model, public, interrupted, effort="off"):
    # Session entries timestamp tool completion. Never export tool arguments or answers.
    entries = lines(path)
    header = next(entries, {})
    require(header.get("type") == "session", "missing session header")
    start = datetime.fromisoformat(header["timestamp"].replace("Z", "+00:00"))
    first = None
    assistants = compactions = 0
    stop = None
    count = 0
    for entry in entries:
        compactions += entry["type"] == "compaction"
        message = entry.get("message", {})
        if message.get("role") == "assistant":
            require(message["provider"] + "/" + message["model"] == model
                    and message["thinkingLevel"] == effort, "different Pi model or effort")
            assistants += 1
            stop = message.get("stopReason")
            if stop not in ("error", "aborted"):
                require(count < len(public), "untraced Pi response")
                turn, usage = public[count], message["usage"]
                if effort == "low":
                    require(usage["reasoning"] == turn["reasoning"]
                            and not any(b["type"] == "thinking" for b in message["content"]),
                            "Pi reasoning differs or leaked")
                require(usage["input"] == turn["read"] and usage["cacheRead"] == turn["reused"]
                        and usage["output"] == turn["generated"], "Pi usage differs from engine")
                count += 1
        elif (message.get("role") == "toolResult" and message.get("toolName") in ("edit", "write", "apply_patch")
              and not message.get("isError") and first is None):
            when = datetime.fromisoformat(entry["timestamp"].replace("Z", "+00:00"))
            first = duration((when - start).total_seconds())
    require(assistants, "missing Pi assistant receipt")
    require(count == len(public) or (count + 1 == len(public) and (interrupted or stop in ("error", "aborted"))),
            "missing Pi responses")
    return dict(first_patch_s=first, compactions=compactions, assistant_messages=assistants, stop=stop)


def verify_attempt(root, task, arm, engine, effort="off", *, pilot=None):
    tid, model = task["id"], ARMS[arm][0]
    run = root / "run"
    artifacts = run / "artifacts"
    rec = read(artifacts / (tid + ".json"))
    patch = artifacts / (tid + ".patch")
    require({p.name for p in artifacts.iterdir()} == {tid + ".json", tid + ".patch"}, "unexpected artifacts")
    patch_bytes = patch.read_text(encoding="utf-8").encode()  # zebench writes with native line endings
    profile = dict(model=model, effort=effort, harness="pi")
    require(all(rec[k] == v for k, v in profile.items()), "wrong aw selection")
    meta = dict(profile, task_count=1, task_set_sha256=digest([tid]), adapter="aw", bounded_mode="agentic_only")
    rows = []
    for name in ("run", "regrade"):
        data = read(run / (name + ".json"))
        require(all(data[k] == v for k, v in meta.items()), "wrong run metadata")
        if name == "regrade":
            require(data["regrade_diffs"] == [], "grade discrepancy")
        row, = data["results"]
        require(row["task_id"] == tid and row["track"] == "agentic" and row["tier"] == task["tier"]
                and row["elapsed_s"] == rec["elapsed_s"], "wrong grade join")
        rows.append(row)
    original, again = rows
    timeout = rec["timed_out"]
    stalled = original["grade_timed_out"]
    if stalled:
        # A matching double timeout alone is insufficient. Require a separate
        # reproduction on the saved patch, without the hidden checks.
        require(stalled is True and patch_bytes and all(
            r["timed_out"] is True and r["passed"] is False and r["returncode"] == 124
            and not r.get("grader_error") and not r.get("error") for r in rows),
            "inconsistent grade timeout")
        proof = read(root / "candidate-hang.json")
        require(proof["patch"] == sha(patch_bytes) and proof["probe"] == sha((root / "probe.log").read_bytes())
                and proof["task"] == tid and proof["cause"], "unverified candidate hang")
    else:
        for row in rows:
            check_grade(row)
    require(type(timeout) is bool and original["agent_timed_out"] is timeout
            and original["timed_out"] is (timeout or stalled)
            and type(stalled) is bool and again["timed_out"] is stalled
            and original["agent_rc"] == rec["returncode"] and original["patch_bytes"] == len(patch_bytes)
            and original["passed"] == again["passed"], "inconsistent run, patch or regrade")
    limit = "native output exceeds its byte bound" in (rec.get("stderr") or "").lower()
    trace = root / "worker/trace.jsonl"
    events = list(lines(trace))
    mode = "silent" if pilot == "silent" else ARMS[arm][1]
    stats = trace_stats(events, mode, engine, timeout or limit, effort, pilot=pilot)
    cleanup = read(root / "cleanup.json")
    require(cleanup["pid"] == stats["pid"] and cleanup.get("worker_pid") == stats["worker_pid"]
            and cleanup["exited"] is True and cleanup["lease_free"] is True,
            "unverified process cleanup")
    session, = (root / "pi/sessions").rglob("*.jsonl")
    public = [e for e in events if e["event"] == "turn" and not e.get("private")]
    pi = session_stats(session, model, public, timeout or limit, effort)
    if effort == "low":
        stats.update(tool_stalls(lines(session), events))
    require(not pi["compactions"], "unexpected Pi compaction")
    reason = "completed"
    if timeout:
        reason = "timeout"
    elif limit:
        reason = "aw_output_limit"
    elif stats["context_exhausted"]:
        reason = "context_exhaustion"
    elif rec["returncode"] or pi["stop"] in ("error", "aborted"):
        reason = "agent_error"
    elif pi["stop"] == "length" or stats["finish"] == "length":
        reason = "generation_limit"
    if stalled:
        stats.update(grade_timeout=True, proof=proof)
    return dict(stats, **pi, passed=again["passed"], timeout=timeout, output_limit=limit,
                seconds=duration(rec["elapsed_s"]), reason=reason, agent_rc=rec["returncode"],
                patch_bytes=len(patch_bytes), patch_sha256=sha(patch_bytes),
                trace_sha256=sha(trace.read_bytes()), session_sha256=sha(session.read_bytes()),
                lease_free=True, exited=True)

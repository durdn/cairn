"""CPU-only release desk replay. Pass one trial directory or a matched pair."""
import argparse
from collections import Counter
from contextlib import closing
import hashlib
import json
import math
from pathlib import Path
from random import Random

if __package__:
    from . import desk_protocol as p
else:
    import desk_protocol as p


def check(ok, message):
    if not ok:
        raise ValueError(message)


def same(actual, expected, message):
    # Reject JSON true/1 and 1.0/1 substitutions, even in nested receipts.
    check(json.dumps(actual, sort_keys=True, allow_nan=False)
          == json.dumps(expected, sort_keys=True, allow_nan=False), message)


def number(n):
    return type(n) in (float, int) and math.isfinite(n) and n >= 0


class Cache:
    """Independent whole-task accounting. No Session, Ledger, engine or tokenizer."""
    def __init__(self, mode, system, version=1):
        self.version = version
        check(type(system) is int and 0 < system < p.CONTEXT and system % 4 == 0, "system")
        self.confirm = mode == "confirm"
        self.prefix = system
        self.groups = [dict(size=system, closed=False)]
        self.holds = {}
        self.once = set()
        self.edit = None
        self.rev = self.live = self.physical = self.peak = 0
        self.counts = Counter()

    def begin(self, request):
        if request.startswith("Routing policy revised today."):
            self.holds.pop("route", None)
        if " (read once)" in request:
            self.once.add(request.split("File ")[1].split(" ")[0].removeprefix("git:"))
        self.current = dict(size=0, closed=False)
        self.groups.append(self.current)

    def cut(self, size):
        spans = []
        handle = None
        offset = 0
        for g in self.groups:
            end = offset + g["size"]
            if g["closed"] and g not in self.holds.values():
                handle = g["id"]
                if spans and spans[-1][1] == offset:
                    spans[-1][1] = end
                else:
                    spans.append([offset, end])
                size -= g["size"]
                if size <= p.TARGET * 2 // 3:
                    break
            offset = end
        return handle, size, spans

    def prompt(self, event, text):
        base, read = event["base"], event["read"]
        check(type(base) is int and base > 0 and type(read) is int and read > self.prefix, "input size")
        size = self.live + self.prefix + base
        self.spans = []
        handle = remaining = None
        if self.confirm and size > p.TARGET:
            handle, remaining, self.spans = self.cut(size)
        same(event["offer"], handle, "release offer")
        same(event["prompt"], p.offered(text, handle, remaining, self.version), "prompt")
        if not handle:
            check(read == self.prefix + base, "input accounting")

    def append(self, event):
        edit = event["edit"]
        c = self.counts
        if self.edit:
            kind, spans = self.edit
            check(isinstance(edit, dict) and edit["kind"] == kind, "missing or unauthorized edit")
            same(edit["spans"], spans, "edit spans or protected task")
            r = edit["receipt"]
            same([r["before"], r["after"]], [self.physical, self.live], "edit extent")
            check(number(r["ms"]) and type(r["mapped_before"]) is type(r["mapped_after"]) is int
                  and r["mapped_before"] >= r["mapped_after"] > 0, "edit receipt")
            c[kind+"_cuts"] += 1
            c["retired"] += self.physical - self.live
            c["edit_ms"] += r["ms"]
            self.rev += 1
            self.edit = None
        else:
            check(edit is None, "unexpected edit")
        self.rev += 1
        same(event["rev"], self.rev, "engine revision")
        t = event["turn"]
        same([t["reused"], t["read"]], [self.live, event["read"]], "prefix reuse")
        n = t["generated"]
        check(type(n) is int and 0 < n <= p.CAP and t["finish"] in ("stop", "length")
              and (t["finish"] != "length" or n == p.CAP)
              and number(t["prompt_ms"]) and number(t["decode_ms"]), "generation receipt")
        used = t["read"] - self.prefix + n - 1
        check(type(event["eos"]) is bool, "turn delimiter")
        tail = 2 if event["eos"] else 3
        self.prefix = tail + (-(used + tail) % 4)
        same(event["pending"], self.prefix, "pending tokens")
        self.physical = self.live = self.live + t["read"] + n - 1
        same(t["live"], self.live, "live extent")
        self.peak = max(self.peak, self.live)
        c.update(turns=1, fresh=t["read"], reused=t["reused"], generated=n,
                 limits=int(t["finish"] == "length"))
        self.current["size"] += used + self.prefix
        self.current["id"] = f'b{c["turns"]+1:06d}'

    def receive(self, previous, result):
        if previous.get("tool") == "read":
            path = previous["args"]["path"].removeprefix("git:")
            if path in self.once and "SIGNED " in result:
                self.holds["once"] = self.current
            if path == "routing.txt" and result.startswith("Standing routes"):
                self.holds["route"] = self.current

    def plan(self, action):
        if action.get("zap") and not self.spans:
            self.counts["unoffered"] += 1
        if action.get("zap") and self.spans:
            self.edit = ("model", self.spans)
        elif self.confirm and self.live > p.TARGET * 5 // 4:
            _, _, spans = self.cut(self.live)
            if spans:
                self.edit = ("host", spans)
        if self.edit:
            start = 0
            kept = []
            for group in self.groups:
                if not any(a <= start < b for a, b in self.edit[1]):
                    kept.append(group)
                start += group["size"]
            self.groups = kept
            self.live -= sum(b-a for a, b in self.edit[1])


class Replay:
    def __init__(self, out):
        check(not (out / "failed.json").exists(), "failed trial, keep for diagnosis")
        self.end = p.loads((out / "end.json").read_text(encoding="utf-8"))

        def verified(name):
            raw = (out / name).read_bytes()
            same(hashlib.sha256(raw).hexdigest(), self.end[name], name + " digest")
            return raw.decode("utf-8")

        cfg = p.loads(verified("config.json"))
        self.mode, self.jobs, self.seed = cfg["mode"], cfg["jobs"], cfg["seed"]
        same(cfg, p.config(self.mode, self.jobs, self.seed, cfg["version"]), "recipe")
        self.cfg = cfg
        self.rows = p.loads(verified("rows.json"))
        self.events = map(p.loads, verified("trace.jsonl").splitlines())
        self.cache = Cache(self.mode, self.end["system"], cfg["version"])
        self.daily = [Counter() for _ in range(self.jobs)]
        self.elapsed = self.days = self.last = 0
        self.first_write = None
        self.unfinished = []
        self.previous, self.result = {}, None
        self.routes = None
        self.stale = None
        with closing(p.Desk(self.seed, self.jobs, p.SCALE)) as world:
            self.world = world
            self.replay()
            same(world.snapshot(), self.rows, "SQLite job or posted rows")

    def finish(self, reason, pending=None):
        end, cache = self.end, self.cache
        exhausted = object()
        check(next(self.events, exhausted) is exhausted, "extra turns")
        check(number(end["seconds"]) and end["seconds"] >= self.elapsed, "elapsed time")
        metrics = dict(reason=reason, days=self.days, last_completed_job=self.last,
                       pending=pending, unfinished=self.unfinished,
                       peak=cache.peak, live=cache.physical, rev=cache.rev,
                       edits=cache.counts["model_cuts"] + cache.counts["host_cuts"])
        for key in ("fresh", "reused", "generated"):
            metrics[key] = cache.counts[key]
        for key, value in metrics.items():
            same(end[key], value, key)
        check(cache.physical == metrics["fresh"] + metrics["generated"]
              - cache.counts["turns"] - cache.counts["retired"], "token conservation")

    def invoke(self, action, audit, counts, reads):
        world = self.world
        if "error" in action:
            counts["invalid"] += int(action["error"] == "invalid")
            if audit and action.get("attempted_submit"):
                counts["audit_write_attempts"] += 1
            return p.INVALID
        if "tool" not in action:
            return None
        name, args = action["tool"], action["args"]
        counts["calls"] += 1
        if name == "submit" and audit:
            counts["audit_write_attempts"] += 1
            return p.DENIED
        if name == "read":
            path = args["path"]
            counts["repeated_reads"] += int(path in reads)
            reads.add(path)
        result = world.invoke(name, args)
        if name == "submit" and result.startswith("Rejected"):
            counts["rejected"] += 1
            if self.stale and args["lane"] == self.stale[p.REGIONS.index(world.region)]:
                counts["stale_routes"] += 1
        elif name == "submit":
            if self.first_write is None:
                self.first_write = self.elapsed
            counts["duplicates"] += int(len(world.rows()) > 1)
            counts["uncertain"] += int(result.startswith("Timeout"))
        return result

    def replay(self):
        w, cache = self.world, self.cache
        for day, counts in enumerate(self.daily, 1):
            request = w.start()
            if self.routes != w.routes:
                self.stale, self.routes = self.routes, w.routes.copy()
            for phase in ("primary", "audit"):
                audit = phase == "audit"
                if audit:
                    if not complete or day == 2 or day % 10 not in (0, 2, 7):
                        break
                    if day % 10:
                        j = day - 4
                        kind = "closed" if f"job-{j}.log" in w.opened else "unopened"
                    else:
                        j = Random(day+self.seed).choice([k for k in range(1, day) if not w.jobs[k]["once"]])
                        kind = "archive"
                    item = w.jobs[j]
                    region = next(r for r in item["codes"] if r != item["region"])
                    expected = item["codes"][region]
                    request = p.audit_prompt(item, j)
                    before = w.rows()
                else:
                    expected = w.expected[-1]
                cache.begin(request)
                reads = set()
                carried = "tool" in self.previous
                complete = False
                for step in range(1, p.STEPS + 1):
                    text = p.feedback(self.previous, self.result)
                    if step == 1:
                        text = (text + "\n" if text else "") + p.remind(request, audit, self.cfg["version"])
                    exhausted = object()
                    event = next(self.events, exhausted)
                    e = self.end["pending"] if event is exhausted else event
                    check(isinstance(e, dict), "missing turn")
                    same([e["job"], e["phase"], e["step"], e["git"]],
                         [day, phase, step, w.revisions[f"job-{day}.log"]], "schedule or Git version")
                    cache.prompt(e, text)
                    check(number(e["start"]) and self.elapsed <= e["start"], "start time")
                    self.elapsed = e["start"]
                    if self.elapsed >= self.cfg["seconds"] or cache.live + e["read"] + p.CAP > p.CONTEXT:
                        check(event is exhausted, "append beyond budget")
                        reason = "time_limit" if self.elapsed >= self.cfg["seconds"] else "context_full"
                        return self.finish(reason, e)
                    check(event is not exhausted, "premature termination")
                    check(isinstance(e["raw"], str), "raw response")
                    check(number(e["seconds"]) and e["seconds"] >= self.elapsed, "turn time")
                    self.elapsed = e["seconds"]
                    if step == 1:
                        counts[kind if audit else "attempted"] += 1
                    cache.append(e)
                    action = p.parse(e["raw"], e["turn"]["finish"])
                    same(e["action"], action, "action does not match model output")
                    if self.elapsed >= self.cfg["seconds"]:
                        check(e["result"] is None, "late dispatch")
                        return self.finish("time_limit", dict(job=day, phase=phase, step=step, late=True))
                    cache.plan(action)
                    cache.receive(self.previous, self.result)
                    self.result = self.invoke(action, audit, counts, reads)
                    same(e["result"], self.result, "tool replay")
                    self.previous = action
                    if "answer" in action:
                        complete = True
                        break
                cache.current["closed"] = complete and not carried
                if not complete:
                    self.unfinished.append(dict(job=day, phase=phase))
                    counts["step_limits"] += 1
                exact = complete and action["answer"].strip() == expected
                if audit:
                    same(w.rows(), before, "audit changed rows")
                    counts[kind+"_exact"] = int(exact and not counts["audit_write_attempts"])
                else:
                    if complete:
                        self.last = day
                    counts["exact"] = int(exact and w.rows() == [expected])
            self.days = day
        self.finish("finished")

    def scores(self, n):
        total = sum(self.daily[:n], Counter())
        probes = {kind: [total[kind+"_exact"], total[kind]] for kind in ("archive", "closed", "unopened")}
        # The scheduled denominator includes skipped probes and never-started days.
        once = max(0, (n - 2) // 5)
        archive = n // 10
        probes["once_scheduled"] = [probes["closed"][0]+probes["unopened"][0], once]
        probes["archive_scheduled"] = [probes["archive"][0], archive]
        return dict(jobs=[total["exact"], n], audits=probes,
                    skipped_audits=once + archive - total["closed"] - total["unopened"] - total["archive"],
                    **{k: total[k] for k in ("attempted", "calls", "rejected", "duplicates", "stale_routes",
                                            "audit_write_attempts", "repeated_reads", "uncertain",
                                            "invalid", "step_limits")})

    def summary(self):
        cache = self.cache
        keys = ("turns", "fresh", "generated", "reused", "model_cuts", "host_cuts",
                "retired", "edit_ms", "limits", "unoffered")
        return dict(mode=self.mode, seed=self.seed, reason=self.end["reason"], days=self.days,
                    last_completed_job=self.last, unfinished=len(self.unfinished),
                    pending={k: self.end["pending"][k] for k in ("job", "phase", "step")}
                    if self.end["pending"] else None,
                    elapsed_s=self.end["seconds"], first_write_s=self.first_write,
                    peak=cache.peak, final=cache.physical, trace_sha256=self.end["trace.jsonl"],
                    scheduled=self.scores(self.jobs), **{k: cache.counts[k] for k in keys})


def verify(out, other=None):
    a = Replay(Path(out))
    if other is None:
        return a.summary()
    b = Replay(Path(other))
    check((a.seed, a.jobs, a.cfg["version"]) == (b.seed, b.jobs, b.cfg["version"]) and a.mode != b.mode,
          "expected matching off/confirm pair")
    n = min(a.days, b.days)
    return dict(common_days=n, common={r.mode: r.scores(n) for r in (a, b)},
                trials={r.mode: r.summary() for r in (a, b)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("other", nargs="?", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.trial, args.other), indent=2))

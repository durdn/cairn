"""One private Pi history. Only public, acknowledged suffixes enter the chat encoder."""
from dataclasses import replace
import hashlib
import json
import re

from memory import Ledger
from engine import LOW_BUDGET, low_reply
from stalls import CycleGuard, WARNING, fingerprint


POLICY = ("Private memory decision. Older completed, recoverable tool exchanges can be released. "
          "The newest exchange and protected items stay. Reply Y to release, N to keep. One letter only.")
RESUME = "Private decision complete. Continue the user's task from the latest results. Never mention memory decisions."
READS = {"read", "ls", "grep", "find"}
PENDING = re.compile(r"\b(?:one[- ]time|do not discard|still running|in progress|pending approval|"
                      r"background process|session id|awaiting input)\b", re.I)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                     separators=(",", ":")).encode()).hexdigest()


def canonical(message):
    role = message["role"]
    content = message.get("content")
    if content is None and role == "assistant":
        content = ""
    if not isinstance(content, str):
        raise ValueError("Text messages only")
    if role == "assistant":
        calls = []
        for call in message.get("tool_calls") or []:
            function = call["function"]
            args = function["arguments"]
            args = json.loads(args) if isinstance(args, str) else args
            if type(args) is not dict:
                raise ValueError("Invalid tool arguments")
            calls.append((call["id"], function["name"], args))
        return role, content, calls
    if role == "tool":
        return role, content, message["tool_call_id"], message.get("observation")
    if role != "user":
        raise ValueError("Unexpected history role")
    return role, content


def observation(name, args):
    if name in READS:
        return True
    if name != "bash" or not isinstance(args.get("command"), str):
        return False
    # This only classifies already completed groups. It never authorizes or replays commands.
    command = args["command"].strip()
    return bool(re.match(r"^(?:cat|ls|pwd|head|tail|rg|grep|find|wc|sed -n|Get-Content|"
                         r"Get-ChildItem|Select-String|git (?:diff|show|log|status|ls-files))\b", command, re.I)
                and not re.search(r"[\n;&|><$()]|(?:-exec|-delete|-i\b|--output)", command))


def disposable(calls, results):
    """Retain writes, unknown sources, pending operations and explicitly one-time results."""
    return bool(calls and not any(PENDING.search(r["content"]) for r in results)
                and all(observation(f["name"], json.loads(f["arguments"]))
                        for f in (call["function"] for call in calls)))


class Reply:
    """Parse control tokens with the same dialect and argument schemas as the Basalt server."""
    def __init__(self, codec, tools, stream):
        from serve.models.qwen4 import Qwen4, MARK
        from serve.util.text import Detokenizer
        marks = {}
        for tag, mark in MARK.items():
            token, = codec.tok.encode(tag, parse_special=True)
            marks[token] = mark
        self.detok = Detokenizer(codec.tok, marks)
        self.parser = Qwen4().parser(False, [t["function"] for t in tools], stream_tools=False)
        self.end, self.stream = codec.end, stream
        self.text, self.calls = [], []

    def accept(self, events):
        for event in events:
            if event.kind == "content" and event.text:
                self.text.append(event.text)
                self.stream(event.text)
            if event.kind == "tool_call":
                call = event.call
                self.calls.append(dict(id=call.id, type="function", function=dict(
                    name=call.name, arguments=json.dumps(call.arguments, ensure_ascii=False))))

    def token(self, token):
        if token != self.end:
            self.accept(self.parser.feed(self.detok.push(token)))

    def finish(self):
        self.accept(self.parser.finish())
        message = dict(role="assistant", content="".join(self.text))
        if self.calls:
            message["tool_calls"] = self.calls
        return message


class Bridge:
    def __init__(self, engine, codec, mode, trace, target=32768, *, effort="off", guard=False):
        if effort not in ("low", "off"):
            raise ValueError("Unsupported thinking level")
        self.effort = effort
        self.engine, self.codec, self.trace = engine, codec, trace
        self.ledger = Ledger(target, engine.context, mode)
        self.history, self.calls, self.reads = [], [], set()
        self.observations = set()
        self.guard = CycleGuard() if guard else None
        self.identity = self.request = self.response = None
        self.newest = None
        self.failed = False
        self.gen = self.encode([], generation=True)

    def encode(self, messages, tools=None, *, first=False, generation=False, private=False):
        segs = self.codec.encoder.encode(messages, tools, reasoning_effort="off" if private else self.effort,
                                         add_generation_prompt=generation)
        # Each invocation prepends the effort system turn. Keep it exactly once.
        if not first:
            if segs[0].tag != "sys/role" or segs[2].tag != "sys/role":
                raise RuntimeError("Unexpected effort prefix")
            segs = segs[3:]
        return [i for s in segs for i in self.codec.tok.encode(s.text, parse_special=s.allow_special)]

    def aligned(self, tokens):
        return tokens + self.codec.pad(len(tokens))

    def receive(self, req, stream):
        if self.failed or self.engine.process.poll() is not None:
            raise RuntimeError("Session lost. Start a new conversation.")
        messages, tools, cap = req["messages"], req["tools"], req["max_tokens"]
        if req.get("effort", "off") != self.effort or req.get("reasoning_budget", 0) != (
                LOW_BUDGET if self.effort == "low" else 0):
            raise ValueError("Mismatched thinking level or budget")
        if type(cap) is not int or not 1 <= cap <= 16384 or not isinstance(req["system"], str):
            raise ValueError("Invalid request")
        identity = digest([req["system"], tools])
        hashes = [digest(canonical(m)) for m in messages]
        key = digest([identity, hashes, cap])
        if key == self.request:
            self.trace("retry", rev=self.engine.rev)
            # Even an identical ID may cause Pi to run the same call twice.
            if self.calls:
                raise ValueError("Tool response already issued. Await its results.")
            stream(self.response["message"]["content"])
            return self.response
        if self.identity not in (None, identity) or hashes[:len(self.history)] != self.history:
            raise ValueError("Divergent history or changed system/tools. Start a new conversation.")
        suffix = messages[len(self.history):]
        if not suffix:
            raise ValueError("Missing new messages")
        results = suffix[:len(self.calls)]
        users = suffix[len(self.calls):]
        expected = [call["id"] for call in self.calls]
        if (any(m["role"] != "tool" for m in results) or
                sorted(m["tool_call_id"] for m in results) != sorted(expected) or
                any(m["role"] != "user" for m in users)):
            raise ValueError("Missing, duplicate or unmatched tool results")
        by_id = {r["tool_call_id"]: r for r in results}
        results = [by_id[i] for i in expected]
        self.failed = True  # Any exception from this point poisons the session.
        response = self.generate(req["system"], tools, results, users, cap, stream)
        self.identity, self.request, self.response = identity, key, response
        self.calls = response["message"].get("tool_calls", [])
        self.history = hashes + [digest(canonical(response["message"]))]
        self.failed = False
        return response

    def append(self, fresh, cap, private, reply=None, *, prefilled=False):
        log, e = self.ledger, self.engine
        log.reserve(e, len(fresh), cap)
        if not private and self.effort == "low":
            answer, turn = low_reply(e, self.codec, fresh, cap, reply.token, prefilled=prefilled)
        else:
            answer = e.append(fresh, cap, None if private else reply.token)
            turn = e.turns[-1]
        if not private:
            message = reply.finish()
        else:
            message = None
        calls = (message or {}).get("tool_calls", [])
        repeats = 0
        for _, name, args in canonical(message)[2] if message else ():
            if observation(name, args):
                key = digest([name, args])
                repeats += key in self.reads
                self.reads.add(key)
        self.trace("turn", rev=e.rev, private=private, **turn, repeat_reads=repeats,
                   write=any(c["function"]["name"] in ("write", "edit", "apply_patch") for c in calls))
        return answer, message, turn

    def record_reply(self, prefix, answer, private=False):
        c, log = self.codec, self.ledger
        tail = [answer[-1]] + ([] if answer[-1] == c.end else [c.end]) + [c.newline]
        live = len(prefix) + len(answer) - 1
        tail += c.pad(live + len(tail))
        log.record(live + len(tail), tail, protected=not private)
        if log.live != self.engine.live:
            raise RuntimeError("Ledger does not match the live engine")

    def warning(self, results, users):
        if not self.guard:
            return []
        if users:
            self.guard = CycleGuard()
            return []
        width = None
        for call, result in zip(self.calls, results, strict=True):
            fn = call["function"]
            action = fingerprint([fn["name"], json.loads(fn["arguments"]), result["observation"]])
            width = self.guard.observe(action) or (width if self.guard.active else None)
        if not width:
            return []
        notice = self.aligned(self.encode([dict(role="system", content=WARNING)]))
        self.trace("warning", period=width, tokens=len(notice))
        return notice

    def silent_cut(self, incoming):
        # Edit the *committed* prefix before accounting for new tool results.
        # The pending call is still protected. Its predecessor can now be released.
        log, e = self.ledger, self.engine
        through, _ = log.proposal(incoming)
        if through is None:
            return
        eligible = log.eligible
        groups = [[b.id, b.tokens, b.id in eligible] for b in log.blocks]
        log.zap(e, {"through": through})
        self.trace("edit", rev=e.rev, source="silent", groups=groups, pending=len(log.pending),
                   incoming=incoming, **e.edits[-1])

    def generate(self, system, tools, results, users, cap, stream):
        log, e = self.ledger, self.engine
        fresh = list(log.pending)
        notice = self.warning(results, users)
        result_ids = self.aligned(self.encode(results)) if results else []
        user_ids = [self.aligned(self.encode([m])) for m in users]
        if not log.blocks:
            system_ids = self.aligned(self.encode([dict(role="system", content=system)], tools, first=True))
            fresh.extend(system_ids)
            log.record(len(system_ids), [])
        if results and self.newest:
            log.unpin(self.newest)
            self.newest = None
        incoming = len(fresh) + len(result_ids) + sum(map(len, user_ids)) + len(notice) + len(self.gen)
        prompt = e.live + incoming
        if prompt > log.target:
            self.trace("pressure", projected=prompt)
            if log.mode == "silent" and log.eligible:
                self.silent_cut(incoming)
        if results:
            # One page-aligned span owns the assistant call AND every matching result.
            fresh.extend(result_ids)
            last = log.blocks[-1]
            log.blocks[-1] = replace(last, tokens=last.tokens + len(result_ids),
                                     protected=not disposable(self.calls, results))
            self.newest = None if log.blocks[-1].protected else log.pin_latest()
            if self.newest and log.mode == "confirm":
                self.observations.add(self.newest)
        for ids in user_ids:
            fresh.extend(ids)
            log.record(len(ids), [])
        # A previous decision and its resume instruction may be retired along
        # with observations. They cannot trigger another decision on their own.
        if log.mode == "confirm" and prompt > log.target and self.observations & log.eligible:
            offer, remaining = log.proposal(len(self.gen) + len(log.pending) + len(notice))
            if offer:
                proposal = f"Target {log.target}. Release through {offer}, leaving about {remaining} tokens. "
                ask = self.encode([dict(role="system", content=proposal + POLICY)], generation=True, private=True)
                decision, _, _ = self.append(fresh + ask, 1, True)
                self.record_reply(ask, decision, private=True)
                accepted = self.codec.tok.decode(decision).strip() == "Y"
                self.trace("decision", through=offer, projected=remaining, accepted=accepted)
                eligible = log.eligible
                groups = [[b.id, b.tokens, b.id in eligible] for b in log.blocks]
                if accepted:
                    log.zap(e, {"through": offer})
                elif not log.backstop(e):
                    self.trace("declined", live=e.live)
                if accepted or e.turns[-1]["live"] != e.live:
                    self.trace("edit", rev=e.rev, source="model" if accepted else "host",
                               groups=groups, pending=len(log.pending), **e.edits[-1])
                    self.observations.intersection_update(b.id for b in log.blocks)
                fresh = list(log.pending)
                resume = self.aligned(self.encode([dict(role="system", content=RESUME)]))
                fresh.extend(resume)
                log.record(len(resume), [], protected=False)
        reply = Reply(self.codec, tools, stream)
        prefix = notice + self.gen if notice else self.gen
        answer, message, turn = self.append(fresh + prefix, cap, False, reply)
        self.record_reply(prefix, answer)
        finish = "tool_calls" if "tool_calls" in message else "stop" if answer[-1] == self.codec.end else "length"
        usage = dict(prompt_tokens=turn["reused"] + turn["read"], completion_tokens=len(answer),
                     cached_tokens=turn["reused"])
        if self.effort == "low":
            usage["reasoning_tokens"] = turn["reasoning"]
        return dict(message=message, finish_reason=finish, usage=usage)

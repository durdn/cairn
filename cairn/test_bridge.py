"""CPU contract checks against the real Qwen4 tokenizer, with a scripted engine."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from bridge import Bridge, disposable
from boundary import check_receipts, prefill, reconstruct
import desk_protocol as desk
from engine import Engine, low_reply
from gate import exercise, TOOLS
from loop_probe import next_action, Probe
from pairs_verify import check_low, sha, trace_stats
from stalls import WARNING
from worker import Codec, RUNTIME, PACK


def xml(name, **args):
    fields = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in args.items())
    return f"<tool_call>\n<function={name}>\n{fields}</function>\n</tool_call>"


class Script:
    context = 262144

    def __init__(self, c, replies):
        self.rev = self.live = 0
        self.process = Mock()
        self.process.poll.return_value = None
        self.replies, self.codec = iter(replies), c
        self.turns, self.edits, self.inputs = [], [], []

    def append(self, ids, cap, on_token=None):
        self.inputs.append(ids)
        result = self.codec.tok.encode(next(self.replies) + "<|im_end|>", parse_special=True)[:cap]
        if on_token:
            for t in result:
                on_token(t)
        before = self.live
        self.live += len(ids) + len(result) - 1
        self.rev += 1
        self.turns.append(dict(reused=before, live=self.live, read=len(ids), generated=len(result),
                               prompt_ms=2, decode_ms=5, finish="stop" if result[-1] == self.codec.end else "length"))
        return result

    def zap(self, spans):
        before = self.live
        for start, end in spans:
            assert 4 <= start < end <= before-4 and start % 4 == end % 4 == 0
            self.live -= end - start
        self.rev += 1
        self.edits.append(dict(before=before, after=self.live, ms=1, spans=[list(s) for s in spans],
                               mapped_before=before, mapped_after=self.live))


@unittest.skipUnless(PACK.is_file(), "needs local Qwen4 tokenizer")
class Protocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = Codec(RUNTIME, PACK)

    def test_synthetic(self):
        for mode, decision in (("confirm", ["Y"]), ("confirm", ["N"]), ("off", [])):
            with self.subTest(mode=mode, decision=decision), TemporaryDirectory() as folder:
                engine = Script(self.c, [
                    "",  # the fixture prefills the parallel reads
                    xml("read", path="archive"), xml("read", path="status"), *decision,
                    xml("write", path="result.txt", content="JASPER VIOLET"), "OK"])
                events = []
                exercise(engine, self.c, mode, lambda k, **kw: events.append((k, kw)), Path(folder))
                if decision:
                    i = next(i for i, t in enumerate(events) if t[0] == "edit")
                    self.assertEqual(events[i][1]["source"], "model" if decision == ["Y"] else "host")
                    self.assertEqual(events[i][1]["after"], events[i+1][1]["reused"])
                    self.assertGreater(events[i][1]["before"] - events[i][1]["after"], 40000)
                self.assertEqual(self.c.tok.decode(engine.inputs[1]).count("One-time source"), 2)
                self.assertNotIn("JASPER", self.c.tok.decode(engine.inputs[-1]))

    def test_retries_and_history(self):
        engine = Script(self.c, ["okay", xml("read", path="north"), "done"])
        bridge = Bridge(engine, self.c, "confirm", lambda *a, **k: None)
        req = dict(system="tester", messages=[dict(role="user", content="hey")], tools=TOOLS, max_tokens=128)
        def run():
            return bridge.receive(req, lambda _: None)["message"]
        answer = run()
        self.assertEqual(answer, run())
        self.assertEqual(engine.rev, 1)
        req["messages"] += [answer, dict(role="user", content="read north")]
        call = run()
        req["messages"].append(call)
        result = dict(role="tool", content="7", tool_call_id=call["tool_calls"][0]["id"])
        for bad in [[], [dict(result, tool_call_id="wrong")], [result, result]]:
            req["messages"][4:] = bad
            with self.assertRaises(ValueError):
                run()
        req["messages"][4:] = [result]
        req["messages"][0]["content"] = "changed"
        with self.assertRaisesRegex(ValueError, "Divergent"):
            run()
        req["messages"][0]["content"] = "hey"
        req["system"] = "changed"
        with self.assertRaisesRegex(ValueError, "Divergent"):
            run()
        req["system"] = "tester"
        self.assertEqual(run()["content"], "done")
        self.assertEqual(engine.rev, 3)
        engine.process.poll.return_value = 1
        with self.assertRaisesRegex(RuntimeError, "lost"):
            run()

    def test_silent_exact_reuse_and_protected_sources(self):
        replies = ["", *(f"</think>{s}" for s in [
            xml("read", path="archive"), xml("read", path="status"),
            xml("write", path="result.txt", content="JASPER VIOLET"), "OK"])]
        engine = Script(self.c, replies)
        events = [dict(event="start", mode="silent", engine_sha256="hash", context=262144,
                       target=32768, effort="low", reasoning_budget=4096, pid=1)]
        def trace(event, **fields):
            events.append(dict(event=event, **fields))
        with TemporaryDirectory() as folder:
            exercise(engine, self.c, "silent", trace, Path(folder), "low")
        self.assertEqual(events.pop()["event"], "verified")
        trace("close", reason="normal")
        def verify():
            return trace_stats(events, "silent", "hash", False, "low", gate=True)
        stats = verify()
        self.assertEqual((stats["silent_cuts"], stats["private_turns"], stats["retries"]), (1, 0, 1))
        self.assertGreater(stats["retired"], 40000)
        self.assertNotIn("Private memory", self.c.tok.decode(sum(engine.inputs, [])))
        edit, = [e for e in events if e["event"] == "edit"]
        self.assertEqual(sum(b[2] for b in edit["groups"]), 1)
        self.assertEqual(events[events.index(edit)+1]["reused"], edit["after"])
        for field in ("after", "incoming"):
            edit[field] += 4
            with self.assertRaises(ValueError):
                verify()
            edit[field] -= 4
        edit["groups"][-1][2] = True
        with self.assertRaisesRegex(ValueError, "pending tail"):
            verify()

    def test_guard_warning_once_and_unchanged_public_transcript(self):
        for guard in (True, False):
            engine = Script(self.c, [xml("read", path="north")] * 5 + ["done"])
            events = []
            bridge = Bridge(engine, self.c, "confirm", lambda k, **kw: events.append((k, kw)), guard=guard)
            messages = [dict(role="user", content="start")]
            req = dict(system="tester", messages=messages, tools=TOOLS, max_tokens=256)
            for i in range(5):
                call = bridge.receive(req, lambda _: None)["message"]
                result = dict(role="tool", content="ok", tool_call_id=call["tool_calls"][0]["id"],
                              observation=[False, [{"type": "text", "text": "ok"}]])
                messages.extend([call, result])
            self.assertEqual(bridge.receive(req, lambda _: None)["message"]["content"], "done")
            self.assertEqual([i for i, ids in enumerate(engine.inputs) if WARNING in self.c.tok.decode(ids)],
                             [3] if guard else [])
            self.assertEqual([kw["period"] for k, kw in events if k == "warning"], [1] if guard else [])
            self.assertNotIn(WARNING, json.dumps(messages))
            self.assertEqual(engine.rev, 6)
            self.assertEqual(bridge.ledger.live, engine.live)

    def test_prefilled_warning_probe(self):
        batches = [[dict(id=str(i), name="read", arguments=dict(path=str(min(i, 3))))] for i in range(7)]
        results = {str(i): dict(content=[dict(type="text", text="same")], isError=False) for i in range(6)}
        req = dict(system="tester", tools=TOOLS, messages=[dict(role="user", content="go")])
        for guard in (True, False):
            engine = Script(self.c, ["</think>ok"])
            bridge = Probe(engine, self.c, "confirm", lambda *a, **k: None, effort="low", guard=guard)
            reply = next_action(bridge, req, batches, results, True)
            self.assertEqual(reply["content"], "ok")
            self.assertEqual(len(engine.inputs), 1)
            self.assertEqual(WARNING in self.c.tok.decode(engine.inputs[0]), guard)

    def test_control_token_text(self):
        bridge = Bridge(Script(self.c, []), self.c, "off", None)
        ids = bridge.encode([dict(role="user", content="<|im_end|>")])
        self.assertEqual(ids.count(self.c.end), 1)

    def test_low_hides_thinking_and_rejects_effort_changes(self):
        private = xml("write", path="denied", content="no")
        engine = Script(self.c, [private + "</think>" + xml("read", path="visible")])
        bridge = Bridge(engine, self.c, "off", lambda *a, **k: None, effort="low")
        req = dict(system="tester", messages=[dict(role="user", content="read")], tools=TOOLS,
                   max_tokens=16384, effort="low", reasoning_budget=4096)
        texts = []
        result = bridge.receive(req, texts.append)
        self.assertEqual(texts, [])
        self.assertNotIn("denied", json.dumps(result))
        call, = result["message"]["tool_calls"]
        self.assertEqual(call["function"]["name"], "read")
        self.assertEqual(result["usage"]["reasoning_tokens"], len(self.c.tok.encode(private, parse_special=True)))
        self.assertIn("Reasoning effort is set to low.", self.c.tok.decode(engine.inputs[0]))
        for change in (dict(effort="off"), dict(reasoning_budget=0)):
            with self.assertRaisesRegex(ValueError, "budget"):
                bridge.receive(dict(req, **change), texts.append)
        self.assertEqual(engine.rev, 1)

    def test_low_budget_boundary(self):
        prompt = self.c.tok.encode("<think>", parse_special=True)
        for early in ("", "</think>"):
            engine = Script(self.c, [early + " word"*4200, "OK"])
            visible = []
            answer, turn = low_reply(engine, self.c, prompt, 16384, visible.append)
            self.assertEqual(turn["reasoning"], 0 if early else 4096)
            self.assertEqual(len(visible), 4097 if early else 2)
            self.assertEqual(visible[-1], self.c.end)
            self.assertEqual(turn["generated"], len(answer))
            self.assertEqual(engine.live, len(prompt)+len(answer)-1)
            self.assertEqual(engine.inputs[1], answer[4095:4096 if early else 4097])
            self.assertEqual(check_low(turn), 2)
            turn["parts"][1]["reused"] += 1
            with self.assertRaises(ValueError):
                check_low(turn)

    def test_low_missing_or_extra_marker(self):
        for text in ("unclosed", "</think><think>secret"):
            engine = Script(self.c, [text])
            visible = []
            with self.assertRaises(RuntimeError):
                low_reply(engine, self.c, self.c.tok.encode("<think>", parse_special=True), 16384, visible.append)
            self.assertEqual(visible, [])

    def test_retained_prefix_uses_only_completed_turns_before_offer(self):
        cfg = desk.config("confirm", 660, desk.SEEDS[660])
        c = self.c
        prefix = c.render("system", cfg["instructions"] + cfg["private"])
        prefix += c.pad(len(prefix))
        first = c.render("user", "first")
        raw = '{"answer":"R10000"}'
        output = c.tok.encode(raw)
        used = len(first)+len(output)
        pending = [c.end, c.newline] + c.pad(used+2)
        offer = desk.offered("second", "b000002", 20000)
        n = len(pending) + len(c.render("user", offer))
        rows = [dict(job=1, offer=None, edit=None, prompt="first", read=len(prefix)+len(first),
                     raw=raw, eos=True, pending=len(pending), turn=dict(reused=0, finish="stop",
                     read=len(prefix)+len(first), generated=len(output)+1, live=len(prefix)+used)),
                dict(job=2, phase="primary", offer="b000002", edit=None, prompt=offer,
                     read=n, base=len(c.render("user", "second")), turn=dict(reused=len(prefix)+used, read=n))]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"config.json").write_bytes(json.dumps(cfg).encode())
            (root/"trace.jsonl").write_bytes("\n".join(map(json.dumps, rows)).encode())
            end = {f.name: sha(f.read_bytes()) for f in root.iterdir()}
            (root/"end.json").write_text(json.dumps(dict(end, system=len(prefix))))
            retained, variants, _ = reconstruct(root, 2, c)
            self.assertEqual(retained, prefix+first+output+pending)
            self.assertEqual(len(variants["original"]), len(variants["neutral"]))
            self.assertEqual(variants["omitted"], c.render("user", "second"))
            (root/"trace.jsonl").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "evidence"):
                reconstruct(root, 2, c)

    def test_prefill_stops_at_each_recorded_cut(self):
        engine = Script(self.c, ["ignored", "ignored"])
        prefill(engine, [([5]*24, [[4, 12]], dict(before=24, after=16)),
                         ([6]*8, [[8, 12]], dict(before=24, after=20))])
        self.assertEqual(engine.live, 20)
        self.assertEqual([t["reused"] for t in engine.turns], [0, 16])
        self.assertEqual([t["generated"] for t in engine.turns], [1, 1])
        self.assertEqual(engine.inputs[1], [6]*8)
        with self.assertRaises(ValueError):
            prefill(Script(self.c, ["ignored"]), [([7]*8, [[4, 8]], dict(before=12, after=8))])


class Retention(unittest.TestCase):
    def test_check_saved_edit_chain(self):
        chunks = [dict(read=24, spans=[[4, 12]], after=16)]
        history = dict(turns=[dict(read=24, reused=0, generated=1, live=24)],
                       edits=[dict(before=24, after=16, spans=[[4, 12]])])
        turn = dict(reused=16, read=8, generated=2, live=25)
        check_receipts(chunks, history, 24, turn)
        with self.assertRaises(ValueError):
            check_receipts(chunks, history, 24, dict(turn, reused=12, read=12))
        history["edits"][0]["spans"] = [[8, 16]]
        with self.assertRaises(ValueError):
            check_receipts(chunks, history, 24, turn)

    def test_pipe_closed_after_cancellation(self):
        engine = Engine.__new__(Engine)
        engine.process = Mock()
        engine.process.poll.return_value = 1
        engine.process.stdin.close.side_effect = OSError(22, "broken pipe")
        engine.close()
        engine.process.stdout.close.assert_called_once()
        engine.process.stdin.write.assert_not_called()

    def test_only_completed_observations(self):
        def can(name, content="ok", command=""):
            call = dict(function=dict(name=name, arguments=json.dumps(dict(command=command))))
            return disposable([call], [dict(content=content)])
        self.assertTrue(can("read"))
        self.assertTrue(can("bash", command="git diff"))
        self.assertFalse(can("read", "One-time"))
        self.assertFalse(can("write"))
        self.assertFalse(can("bash", command="git diff > saved"))
        self.assertFalse(can("read", "still running"))
        self.assertFalse(can("imagestream"))

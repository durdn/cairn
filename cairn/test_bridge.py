"""CPU contract checks against the real Qwen4 tokenizer, with a scripted engine."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from bridge import Bridge, disposable
from engine import Engine
from gate import exercise, TOOLS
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

    def append(self, ids, cap, on_token):
        self.inputs.append(ids)
        result = self.codec.tok.encode(next(self.replies) + "<|im_end|>", parse_special=True)[:cap]
        if on_token:
            for t in result:
                on_token(t)
        before = self.live
        self.live += len(ids) + len(result) - 1
        self.rev += 1
        self.turns.append(dict(reused=before, live=self.live, read=len(ids)))
        return result

    def zap(self, spans):
        before = self.live
        for start, end in spans:
            assert 4 <= start < end <= before-4 and start % 4 == end % 4 == 0
            self.live -= end - start
        self.rev += 1
        self.edits.append(dict(before=before, after=self.live))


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

    def test_control_token_text(self):
        bridge = Bridge(Script(self.c, []), self.c, "off", None)
        ids = bridge.encode([dict(role="user", content="<|im_end|>")])
        self.assertEqual(ids.count(self.c.end), 1)


class Retention(unittest.TestCase):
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

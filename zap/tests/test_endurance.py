"""Small, local contract tests for the long-session harness."""

from unittest import TestCase
from types import SimpleNamespace
from zap.ledger import Conflict
from zap.session import Session, Segment
from zap.study.endurance.examples import Tape
from zap.study.endurance.desk import ticket_mode
from zap.study.endurance.requests import request, pack
from zap.study.endurance.verify import strict


class EnduranceTest(TestCase):
    def test_eligibility_and_deletion_are_separate(self):
        s = Session(Tape(), None)
        self.addCleanup(s.close)
        bot = ticket_mode(SimpleNamespace(session=s, tools=None))
        s.append(
            0,
            [
                Segment([1], "instructions", True),
                Segment([2], "user", True),
                Segment([3], "tool_call", False, "read", "a"),
                Segment([4], "tool_result", False, "read", "a"),
            ],
        )
        with self.assertRaises(Conflict):
            bot.memory.select(s, {"through": "previous"}, set())
        self.assertTrue(s.blocks["b0002"].protected)
        s.append(1, [Segment([5], "user", True), Segment([6], "manifest")])
        self.assertEqual(s.tokens, [1, 2, 3, 4, 5, 6])
        self.assertEqual(s.retired_tokens, 0)
        ids, _ = bot.memory.select(s, {"through": "previous"}, set())
        self.assertEqual(ids, ["b0002", "b0003", "b0004"])
        s.zap(s.epoch, "tool", ids)
        self.assertEqual(s.tokens, [1, 5, 6])
        with self.assertRaises(Conflict):
            s.zap(s.epoch, "overwrite", ["b0005"])
        with self.assertRaises(Conflict):
            s.zap(s.epoch, "system", ["b0001"])
        with self.assertRaises(Conflict):
            bot.memory.select(s, {"through": "previous"}, set())

    def test_default_policy_does_not_change(self):
        s = Session(Tape(), None)
        self.addCleanup(s.close)
        s.append(0, [Segment([1], "user", True)])
        s.append(1, [Segment([2], "user", True)])
        self.assertTrue(all(b.protected for b in s.blocks.values()))
        with self.assertRaises(Conflict):
            s.zap(s.epoch, "old", ["b0001"])

    def test_current_request_only(self):
        tokens = [200000, 1, 200010, 200000, 2, 3, 200010, 55]
        self.assertEqual(request(tokens), [2, 3])
        self.assertEqual(len(pack(request(tokens))), 80)
        self.assertEqual(request([200000, *range(300), 200010]), list(range(220, 300)))

    def test_audit_rejects_side_effects(self):
        query = dict(
            complete=True,
            trace=[dict(finish="stop")],
            events=[],
            answer="B3210",
            expected="B3210",
        )
        self.assertTrue(strict(query))
        self.assertFalse(strict(dict(query, events=[dict(name="submit")])))
        self.assertFalse(strict(dict(query, answer="Could be B3210")))

    def test_generation_diagnostic_only_records_structure(self):
        from zap.study.endurance.instrument import structure
        from zap.chat import MODEL, THINK, TEXT, CALL

        stats = structure(
            [3, 4] + [7, 8, 9] * 100, {MODEL: 3, THINK: 4, TEXT: 5, CALL: 6}
        )
        self.assertEqual(stats["channels"], ["reasoning"])
        self.assertEqual(stats["markers"], 1)
        self.assertEqual(stats["length"], 302)
        self.assertGreater(stats["repeat8"], 0.97)

    def test_masked_attention_is_the_same_as_one_request(self):
        try:
            import mlx.core as mx
        except ImportError:
            self.skipTest("requires MLX")
        from zap.study.endurance.network import attend

        x = mx.array([[2.0, 3.0], [0.1, 0.3]])
        bank = mx.array([[9.0, 9.0], [1.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
        ids = mx.array([[1, 2, 0], [3, 0, 0]])
        for key in ("query", "q"):
            w = {k: mx.eye(2) for k in (key, "k", "v")}
            batched = attend(x, bank, w, ids)
            for i, seq in enumerate([bank[1:3], bank[3:]]):
                self.assertTrue(mx.allclose(batched[i], attend(x[i : i + 1], seq, w)))

    def test_keep_one_tool_pair(self):
        s = Session(Tape(), None)
        self.addCleanup(s.close)
        bot = ticket_mode(SimpleNamespace(session=s, tools=None))
        s.append(
            0,
            [
                Segment([1], "user", True),
                Segment([2], "tool_call", False, "read", "c"),
                Segment([3], "tool_result", False, "read", "c"),
                Segment([4], "assistant_text"),
            ],
        )
        s.append(1, [Segment([5], "user", True)])
        ids, _ = bot.memory.select(s, {"through": "previous", "keep": ["b0003"]}, set())
        self.assertEqual(ids, ["b0001", "b0004"])
        s.zap(s.epoch, "keep", ids)
        self.assertEqual(s.tokens, [2, 3, 5])

    def test_an_unopened_report_is_not_a_recall(self):
        from zap.study.endurance.verify import was_closed

        q = dict(
            once=True,
            source=1,
            lag=1,
            events=[
                dict(
                    name="read",
                    args=dict(path="job-1.log"),
                    result="SIGNED North C4444",
                )
            ],
        )
        first = dict(events=[])
        rows = [dict(primary=first, audit=None), dict(primary=dict(events=[]), audit=q)]
        self.assertFalse(was_closed(rows, q))
        first["events"] = q["events"]
        self.assertTrue(was_closed(rows, q))

    def test_edit_must_be_verified_and_never_doubled(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from zap.study.endurance.configs import Repo

        with TemporaryDirectory() as d:
            r = Repo(Path(d), 4)
            item = r.start(1, False)
            n = item["expected"]
            args = dict(component=item["component"], build=n)
            r.invoke("pin", args)
            self.assertFalse(r.score(n, "stop")["exact"])
            r.invoke("read", dict(path="pins.json"))
            self.assertTrue(r.score(n, "stop")["exact"])
            r.invoke("pin", args)
            r.invoke("read", dict(path="pins.json"))
            self.assertFalse(r.score(n, "stop")["exact"])

    def test_replace_explicit_source(self):
        from zap.study.endurance.desk import ReferenceMemory

        s = Session(Tape(), None)
        self.addCleanup(s.close)
        ticket_mode(SimpleNamespace(session=s, tools=None))
        mem = ReferenceMemory()
        for i in [1, 2]:
            s.append(
                s.epoch,
                [
                    Segment([i], "user", True),
                    Segment([10 + i], "tool_call", False, "read", str(i)),
                    Segment([20 + i], "tool_result", False, "read", str(i)),
                ],
            )
            _, note = mem.select(s, {"note": "@pin latest"}, set())
            self.assertEqual(note, f"@pin b{i * 3:04}")
            mem.save_note(note)
        s.append(s.epoch, [Segment([3], "user", True)])
        ids, _ = mem.select(s, {"through": "previous"}, set())
        self.assertEqual(ids, ["b0001", "b0002", "b0003", "b0004"])
        with self.assertRaises(Conflict):
            mem.select(s, {"block_ids": ["b0005"]}, set())
        s.zap(s.epoch, "clear", ids)
        self.assertEqual(s.tokens, [12, 22, 3])

    def test_marker_stops_pressure_correction_inside_arguments(self):
        try:
            import mlx.core as mx
        except ImportError:
            self.skipTest("requires MLX")
        from zap.study.endurance.network import residual

        x = mx.ones((2, 2))
        w = dict(
            down=mx.eye(2), up=mx.eye(2), bias=mx.zeros((2,)), level=mx.zeros((2,))
        )
        base = residual(x, 0.8, w)
        w.update(
            mod_in=mx.eye(2),
            mod_out=mx.eye(2),
            mod_slope=mx.ones((2,)),
            mod_shift=mx.zeros((2,)),
            header=mx.array([1]),
        )
        result = residual(x, 0.8, w, marker=mx.array([[True], [False]]))
        self.assertTrue(mx.allclose(base[1], result[1]))
        self.assertFalse(mx.allclose(base[0], result[0]))

    def test_filename_comes_from_the_pinned_call(self):
        from zap.study.endurance.desk import LabeledMemory
        from zap.chat import CALL, END, MODEL

        s = Session(Tape(), None)
        self.addCleanup(s.close)
        mem = LabeledMemory(
            lambda ids: MODEL
            + "read"
            + CALL
            + '{"name":"read","args":{"path":"file.log"}}'
            + END
        )
        mem.configure([dict(role="system", content="target length: low")], 180224)
        s.append(
            0,
            [
                Segment([1], "tool_call", False, "read", "x"),
                Segment([2], "tool_result", False, "read", "x"),
            ],
        )
        self.assertNotIn("file.log", mem.notice(s, [], []))
        _, note = mem.select(s, {"note": "@pin latest"}, set())
        mem.save_note(note)
        self.assertIn('Retained file "file.log"', mem.notice(s, [], []))
        mem.save_note("Done")
        self.assertNotIn("file.log", mem.notice(s, [], []))

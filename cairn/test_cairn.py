"""CPU-only tests. No model files or running services required."""
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from engine import Engine, Session
from memory import Ledger
from report import describe
from trial import tickets


class Fake:
    def __init__(self):
        self.ids = []
        self.moves = []

    @property
    def live(self):
        return len(self.ids)

    def append(self, ids, cap):
        # Alternate a truncated output with a normal end.
        out = [3] if cap == 1 else [4, 5, 6]
        self.ids.extend(ids + out[:-1])
        return out

    def zap(self, spans):
        self.moves.append(spans)
        for start, end in reversed(spans):
            del self.ids[start:end]


class Tiny:
    end, newline = 6, 9

    @staticmethod
    def render(role, text):
        return ([1] if role == "system" else [2]) * 8 + [int(text)] * 5

    @staticmethod
    def pad(length):
        return [9] * (-length % 4)

    tok = SimpleNamespace(decode=str)


class Memory(unittest.TestCase):
    def setUp(self):
        self.log = Ledger(256, 512)
        self.engine = Fake()
        self.session = Session(self.engine, Tiny(), self.log, "10")
        for i in range(11, 17):
            self.session.ask(str(i), cap=1 if i == 12 else 4, ticket=i != 13)

    def test_scattered(self):
        ids = self.engine.ids
        before = ids.copy()
        self.assertIn([3, 6, 9], [ids[i:i+3] for i in range(len(ids))])
        self.assertEqual(ids.count(3), 1)
        self.assertEqual(ids.count(6), 5)
        self.assertEqual(self.log.live, len(ids))
        self.log.zap(self.engine, {"through": "b000006", "keep": ["b000002"], "note": "resume"})
        self.assertEqual(self.log.note, "resume")
        self.assertEqual(self.engine.moves, [[(36, 52), (72, 112)]])
        self.assertEqual(ids, before[:36] + before[52:72] + before[112:])
        self.assertEqual([x.id for x in self.log.blocks], ["b000001", "b000002", "b000004", "b000007"])
        self.assertEqual(self.log.live, len(ids))
        self.session.ask("17", ticket=True)
        self.assertEqual(ids.count(6), 3)
        self.assertEqual(self.log.blocks[-1].id, "b000008")
        self.log.zap(self.engine, {"block_ids": ["b000007", "b000002"]})
        self.assertEqual(ids.count(6), 1)
        self.assertEqual(self.log.retired, 96)

    def test_rejections_do_not_mutate(self):
        for bad in [{}, None, {"block_ids": ["b000007"]}, {"block_ids": ["b000004"]},
                    {"through": "b000001"}, {"through": "b000002", "block_ids": []},
                    {"block_ids": ["b000002"]*2}, {"keep": []}, {"through": "gone"},
                    {"block_ids": [[]]}, {"through": "b000002", "keep": ["stale"]},
                    {"note": "a"*1201}, {"note": None}, {"junk": 7}]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.log.zap(self.engine, bad)
        self.assertEqual(self.engine.moves, [])
        self.assertEqual(self.log.note, "")
        self.log.zap(self.engine, {"note": "first"})
        self.log.zap(self.engine, {"note": "second"})
        self.assertEqual(self.log.note, "second")
        self.assertEqual(self.log.commits, 0)
        self.log.zap(self.engine, {"block_ids": ["b000002"]})
        with self.assertRaises(ValueError):
            self.log.zap(self.engine, {"block_ids": ["b000002"]})

    def test_no_commit_on_failure(self):
        before = self.log.live
        self.engine.zap = lambda spans: None
        with self.assertRaises(RuntimeError):
            self.log.zap(self.engine, {"through": "b000002", "note": "uncommitted"})
        self.assertEqual((self.log.live, self.log.note), (before, ""))

    def test_open_sources(self):
        source = self.log.pin_latest()
        self.session.ask("17", ticket=True)
        self.session.ask("18", ticket=True)
        with self.assertRaises(ValueError):
            self.log.zap(self.engine, {"block_ids": [source]})
        self.log.zap(self.engine, {"through": "b000008"})
        self.assertIn(16, self.engine.ids)
        self.assertNotIn(17, self.engine.ids)
        self.log.unpin(source)
        self.log.zap(self.engine, {"block_ids": [source]})
        self.assertNotIn(16, self.engine.ids)
        self.assertIn(13, self.engine.ids)
        self.session.ask("19")
        with self.assertRaises(ValueError):
            self.log.pin_latest()

    def test_governor(self):
        log = Ledger(128, 256, "fifo")
        engine = Fake()
        session = Session(engine, Tiny(), log, "10")
        for i in range(1000):
            session.ask(str(20+i), cap=4, ticket=True)
            self.assertLessEqual(log.live, 144)
            self.assertEqual(log.live, engine.live)
            self.assertEqual(engine.ids.count(10), 5)
        self.assertGreater(log.retired, 19000)
        self.assertLess(log.commits, 990)  # hysteresis batches multiple releases

    def test_overflow(self):
        for mode in ("fifo", "off", "model"):
            log = Ledger(32, 90, mode)
            engine = Fake()
            session = Session(engine, Tiny(), log, "10")
            with self.assertRaises(OverflowError):
                for _ in range(8):
                    session.ask("11", cap=4, ticket=mode != "fifo")
            self.assertEqual(engine.moves, [])
            self.assertEqual(log.live, engine.live)

    def test_backstop_has_a_grace_interval_and_protected_floor(self):
        with self.assertRaises(ValueError):
            self.log.backstop(self.engine)
        log, engine = Ledger(128, 512, "confirm"), Fake()
        session = Session(engine, Tiny(), log, "10")
        session.ask("11", ticket=True)
        source = log.pin_latest()
        session.ask("12")
        for i in range(1000):
            session.ask(str(20+i), ticket=True)
            before = log.live
            retired = log.backstop(engine)
            self.assertEqual(bool(retired), before > 160)
            self.assertLessEqual(log.live, 85 if retired else 160)
            self.assertEqual(log.live, engine.live)
            self.assertEqual(engine.ids.count(10), 5)
            self.assertEqual(engine.ids.count(11), 5)
            self.assertEqual(engine.ids.count(12), 5)
            self.assertEqual(engine.ids.count(20+i), 5)
        log.unpin(source)
        log.target = 8
        self.assertGreater(log.backstop(engine), 0)
        self.assertEqual(log.backstop(engine), 0)
        self.assertNotIn(11, engine.ids)
        self.assertGreater(log.live, log.target)
        self.assertIn(12, engine.ids)
        self.assertIn(1019, engine.ids)

    def test_guidance_has_no_side_effects(self):
        self.log.mode = "guided"
        self.assertIn("Room available", self.log.guidance(4))
        self.assertIn('"through":"b000007"', self.log.guidance(160))
        self.assertEqual(self.engine.moves, [])
        self.assertNotIn("b000001", self.log.guidance(200))
        with self.assertRaises(OverflowError):
            self.log.reserve(self.engine, 385, 40)
        self.assertEqual(self.engine.moves, [])


class Wire(unittest.TestCase):
    def mock(self, lines):
        engine = Engine.__new__(Engine)
        engine.rev, engine.live, engine.context = 2, 20, 128
        engine.turns, engine.edits = [], []
        engine.process = SimpleNamespace(stdout=io.StringIO(lines), stdin=io.StringIO())
        return engine

    def test_reuse(self):
        engine = self.mock("INFO ok\nRESUME 20\nPL 1\nT 9\nT 7\nCAIRN 3 23\n"
                           "DONE 2 22 2.0 4.1 stop 0 0 20 0 0 0 0 0.0 2 0 2\nZAPPED 4 19 1024 512\n")
        self.assertEqual(engine.append([4, 9], 8), [9, 7])
        engine.zap([(8, 12)])
        self.assertEqual(engine.process.stdin.getvalue(), "APPEND 2 20 8 4,9\nZAP 3 23 8 12\n")
        self.assertEqual((engine.rev, engine.live), (4, 19))

    def test_refuse_replay(self):
        engine = self.mock("T 7\nCAIRN 3 22\nDONE 1 22 2.0 4.1 stop 0 0 0 0 0 0 0 0.0 22 0 1\n")
        with self.assertRaises(RuntimeError):
            engine.append([4, 9], 8)
        self.assertEqual(engine.turns, [])

    def test_receipt_audit(self):
        records = [
            dict(args=["--max-context", "128"], target=16, mode="guided", engine_sha256="fixture"),
            dict(turn=dict(read=20, generated=1, live=20, reused=0), ticket=0,
                 kind="LOOKUP", reply='{"answer":"147"}', expected="147", exact=True,
                 live=12, retired=8, commits=1),
            dict(test="tickets", done=1, correct=1, reason="finished", requested=1, retired=8, resumes=0,
                 resume_correct=0, mean_width=0, mean_first=None, mean_last=None, invalid=0, rejected=0,
                 edits=[dict(before=20, after=12, mapped_before=100, mapped_after=100, ms=0.25)]),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "parity.out").write_text("GPU parity passed")

            def audit():
                (root / "trial.out").write_text("\n".join(map(json.dumps, records)))
                return describe(root)

            self.assertEqual(audit()["final"], 12)
            records[1]["expected"] = "148"
            with self.assertRaisesRegex(ValueError, "answer score"):
                audit()
            records[1]["turn"]["reused"] = 3
            with self.assertRaisesRegex(ValueError, "prefix mismatch"):
                audit()


class Trial(unittest.TestCase):
    def test_confirm_accepts_only_an_active_offer(self):
        class TicketCodec(Tiny):
            @staticmethod
            def render(role, text):
                return [11] * 13

        for action, accepted in [('"zap":true', True), ('"zap":false', False),
                                 ('"zap":1', False), ('"zap":{"through":"b000002"}', False),
                                 ('"zap":true,"extra":1', False)]:
            with self.subTest(action=action):
                codec = TicketCodec()
                codec.tok = SimpleNamespace(decode=lambda _: '{"answer":"x",' + action + '}')
                engine = Fake()
                engine.turns, engine.edits = [{}], []
                log = Ledger(140, 2048, "confirm")
                with patch("trial.emit") as emit:
                    tickets(engine, codec, log, count=24, lines=0, delay=11, pin_open=True)
                self.assertEqual(emit.call_args.kwargs["sources_at_resume"], 2)
                self.assertFalse(log.pinned)
                self.assertEqual(bool(engine.moves), accepted)
                if accepted:
                    self.assertGreater(emit.call_args.kwargs["rejected"], 0)  # premature yes
                    self.assertEqual(engine.moves[0][0][0], 36)  # system and HOLD
                    self.assertEqual(log.live, engine.live)

    def test_long_delay_pin(self):
        class TicketCodec(Tiny):
            @staticmethod
            def render(role, text):
                return [11] * 13

            tok = SimpleNamespace(decode=lambda _: '{"answer":"wrong"}')

        for pinned in (False, True):
            engine = Fake()
            engine.turns, engine.edits = [{}], []
            log = Ledger(180, 400, "fifo")
            with patch("trial.emit") as emit:
                tickets(engine, TicketCodec(), log, count=24, lines=0, delay=11, pin_open=pinned)
            summary = emit.call_args.kwargs
            self.assertEqual(summary["resumes"], 2)
            self.assertEqual(summary["sources_at_resume"], 2 if pinned else 0)
            self.assertEqual(summary["correct"], 0)
            self.assertFalse(log.pinned)


if __name__ == "__main__":
    unittest.main()

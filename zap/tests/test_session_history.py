import unittest
from concurrent.futures import ThreadPoolExecutor

from zap.ledger import Conflict
from zap.session import Lost, Segment, Session
from zap.tests.test_zap import FakeNative


class SessionHistoryTests(unittest.TestCase):
    def test_spilled_handles_and_receipts_survive_reuse_across_threads(self):
        session = Session(FakeNative(), None, limit=1024)
        session.max_blocks = 4
        session.max_operations = 2
        session.append(
            0,
            [
                Segment([1], "system", True),
                Segment([2], "tool_call", name="read", group="a"),
                Segment([3], "tool_result", name="read", group="a"),
                Segment([4], "assistant_text"),
            ],
        )
        op = "old-\udfff"
        retired = session.zap(1, op, ["b0003"])
        session.append(
            session.epoch, [Segment([5], "reasoning"), Segment([6], "assistant_text")]
        )
        self.assertEqual(session.next_id(), "b0007")
        self.assertNotIn("b0003", session.blocks)
        self.assertEqual(session.block("b0003").group, "a")
        self.assertEqual(session.block("b0003").spans, ())
        mixed = session.zap(session.epoch, "mixed", ["b0002", "b0005"])
        self.assertEqual(mixed["zapped"], ["b0005"])
        self.assertEqual(session.tokens, [1, 4, 6])
        self.assertEqual(
            session.zap(session.epoch, "spent", ["b0003"])["tokens_removed"], 0
        )
        self.assertNotIn(op, session.retries)
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda _: session.zap(1, op, ["b0003"]), range(12)))
        self.assertTrue(all(r == retired for r in results))
        for args in (
            (1, op, ["b0005"]),
            (session.epoch, "bad", ["b9999"]),
            (session.epoch, "bad", ["b3"]),
            (session.epoch, "bad", ["b0002", "b0002"]),
            (session.epoch, "bad", ["b0003", "b0001"]),
        ):
            with self.assertRaises(Conflict):
                session.zap(*args)
        session.close()
        self.assertIsNone(session.history.db)
        with self.assertRaises(Lost):
            session.zap(1, op, ["b0003"])

    def test_live_limit_refuses_append_before_mutating_a_usable_cache(self):
        s = Session(FakeNative(), None, limit=8)
        s.max_blocks = 2
        s.append(0, [Segment([7], "system", True), Segment([8], "assistant_text")])
        with self.assertRaisesRegex(Conflict, "block limit"):
            s.append(s.epoch, [Segment([9], "reasoning")])
        self.assertEqual(s.state, [7, 8])
        s.zap(s.epoch, "release", ["b0002"])
        s.append(s.epoch, [Segment([9], "reasoning")])
        self.assertEqual(s.tokens, [7, 9])
        self.assertEqual(s.next_id(), "b0004")
        s.close()

    def test_spill_failure_preserves_old_receipts_and_live_tokens(self):
        from unittest.mock import patch

        s = Session(FakeNative(), None, limit=8)
        s.max_operations = 1
        s.append(0, [Segment([1], "reasoning"), Segment([2], "reasoning")])
        first = s.zap(s.epoch, "old", ["b0001"])
        epoch = s.epoch
        with patch.object(
            s.history, "store_operations", side_effect=OSError("no space")
        ):
            with self.assertRaises(OSError):
                s.zap(epoch, "new", ["b0002"])
        self.assertEqual(s.tokens, [2])
        self.assertEqual(s.epoch, epoch)
        self.assertEqual(s.zap(0, "old", ["b0001"]), first)
        self.assertEqual(s.zap(epoch, "new", ["b0002"])["tokens_removed"], 1)
        s.close()

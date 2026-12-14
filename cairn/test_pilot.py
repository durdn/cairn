"""CPU-only checks of bounded repetition detection, batch ordering and trial isolation."""
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from pairs import prepare
from capacity import extent
from pairs_verify import check_ranges
from pilot import effects
from stalls import CycleGuard


def transcript(*turns):
    entries = []
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)

    def add(**m):
        entries.append(dict(timestamp=(start + timedelta(seconds=len(entries))).isoformat(), message=m))

    for i, calls in enumerate(turns):
        batch, results = [], []
        for j, call in enumerate(calls):
            key = f"{i}-{j}"
            name, arg, result, failed = call
            batch.append(dict(type="toolCall", id=key, name=name, arguments=arg))
            if result is not None:
                results.append(dict(role="toolResult", toolCallId=key, isError=failed,
                                    content=[dict(type="text", text=result)]))
        add(role="assistant", content=batch)
        for result in reversed(results):
            add(**result)
    return entries


class Pilot(unittest.TestCase):
    def test_capacity_accounts_for_reservations_and_unobserved_reuse(self):
        private = dict(event="turn", reused=40000, read=100, private=True)
        cut = dict(event="edit", before=40100, after=100)
        public = dict(event="turn", reused=100, read=20, private=False, cap=16384)
        self.assertEqual(extent([private, cut])["next_reuse"], 0)
        self.assertEqual(extent([private, cut, public]),
                         dict(edits=1, next_reuse=1, retired=40000, max_reserved=40101,
                              same_turns_without_deletion=56504))
        with self.assertRaises(ValueError):
            extent([private, cut, dict(public, reused=101)])

    def test_long_cycle_one_warning_and_rearm(self):
        for width in range(1, 10):
            guard = CycleGuard()
            notices = [guard.observe(i % width) for i in range(600)]
            self.assertEqual([(i, w) for i, w in enumerate(notices, 1) if w],
                             [(width*3, width)] if width < 9 else [])
            self.assertLessEqual(len(guard.window), 24)
            self.assertEqual([guard.observe(-1) for _ in range(3)], [None, None, 1])

    def test_result_order_and_departure(self):
        a = ("bash", {"command": "ls", "timeout": 1}, "out", False)
        a2 = ("bash", {"timeout": 1, "command": "ls"}, "out", False)
        b = ("read", {"path": "b"}, "text", False)
        w = ("write", {"path": "a", "content": "ok"}, "saved", False)
        result = effects(transcript([a, b], [a2, b], [a, b], [w], [w]))
        self.assertEqual(result["episodes"], [dict(after=3, period=2, distinct_turn=4, distinct_s=1)])
        self.assertEqual((result["writes"], result["duplicate_writes"]), (2, 1))
        self.assertEqual(effects(transcript([a, a, a, b]))["episodes"], [])

    def test_changed_observation_or_missing_result_breaks_a_cycle(self):
        a = ("bash", {"command": "ls"}, "out", False)
        for other in (("out", True), ("new", False), (None, False)):
            self.assertEqual(effects(transcript([a], [a], [(*a[:2], *other)], [a], [a]))["episodes"], [])

    def test_silent_accounts_for_incoming_tokens_when_stopping(self):
        groups = [["b1", 8000, False], ["b2", 14000, True], ["b3", 4000, True],
                  ["b4", 6000, True], ["b5", 4000, False]]
        cut = dict(groups=groups, pending=4, before=35996, after=17996, source="silent", incoming=2000,
                   spans=[[8000, 26000]], mapped_before=100, mapped_after=50)
        self.assertEqual(check_ranges(cut, None), 11996)
        for end in (22000, 32000):
            with self.assertRaises(ValueError):
                check_ranges(dict(cut, after=35996-(end-8000), spans=[[8000, end]]), None)

    def test_isolation(self):
        with TemporaryDirectory() as d, patch.dict(os.environ, CAIRN_PILOT="guard"):
            self.assertNotIn("CAIRN_PILOT", prepare(Path(d) / "base", "B", "low"))
            self.assertEqual(prepare(Path(d) / "auto", "B", "low", pilot="silent")["CAIRN_PILOT"], "silent")
            with self.assertRaises(ValueError):
                prepare(Path(d) / "bad", "A", "low", pilot="guard")

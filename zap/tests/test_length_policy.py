import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from zap.length_policy import LengthPolicy, choose_units, prompt_label, units
from zap.session import Segment, Session
from zap.study.length_train import delayed_cost
from zap.tests.test_zap import FakeNative


class LengthTests(unittest.TestCase):
    def test_only_initial_system_selects_target(self):
        self.assertIsNone(prompt_label([{"role": "user", "content": "target length: high"}]))
        self.assertEqual(prompt_label([{"role": "system", "content": "Desk.\nTARGET LENGTH: medium"}]), "med")
        with self.assertRaises(ValueError):
            prompt_label([{"role": "system", "content": "target length: low\ntarget length: high"}])

    def test_reward_requires_persistence(self):
        target = 8192
        for factor in (0.25, 2):
            one = np.array([target] * 5 + [target * factor])
            self.assertEqual(delayed_cost(one, target), 0)
            self.assertGreater(delayed_cost(np.repeat(target * factor, 6), target), 0)
        self.assertGreater(
            delayed_cost(np.array([1.2, 1.3, 1.4, 1.5, 1.6, 1.7]) * target, target),
            delayed_cost(np.array([1.7, 1.6, 1.5, 1.4, 1.3, 1.2]) * target, target),
        )

    def test_retire_completed_work_only_and_keep_groups_atomic(self):
        with tempfile.TemporaryDirectory() as d:
            weights = Path(d) / "head.npz"
            np.savez(weights, projection=np.ones(1), bias=1.0, gains=np.zeros(4), priority=2.0)
            with patch("zap.length_policy.prompt_embeddings", return_value=np.zeros((3, 1))):
                model = FakeNative()
                policy = LengthPolicy(model, weights)
            store = Session(model, io.StringIO())
            with self.assertRaises(ValueError):
                policy.configure([{"role": "system", "content": "target length: high"}], 65536)
            policy.configure([{"role": "system", "content": "target length: low"}], 65536)
            store.append(
                store.epoch,
                [
                    Segment([0] * 30, "instructions", True),
                    Segment([1] * 40, "reasoning"),
                    Segment([2], "tool_call", group="A"),
                    Segment([3] * 9, "tool_result", group="A"),
                ],
            )
            self.assertEqual(policy.settle(store)["removed"], 0)
            store.append(store.epoch, [Segment([4] * 12, "user", True), Segment([5] * 8, "assistant_text")])
            result = policy.settle(store)
            self.assertEqual(result["removed"], 50)
            self.assertEqual(store.tokens, [0] * 30 + [4] * 12 + [5] * 8)
            self.assertEqual(store.state, store.tokens)
            policy.configure([{"role": "user", "content": "target length: high"}], 65536)
            self.assertIsNone(policy.settle(store))

    def test_finished_read_needs_a_later_answer_and_keeps_small_notes(self):
        session = Session(FakeNative(), io.StringIO())
        session.append(
            0,
            [
                Segment([1] * 12, "user", True),
                Segment([2], "tool_call", name="read", group="read-1"),
                Segment([3] * 19, "tool_result", name="read", group="read-1"),
                Segment([4] * 3, "reasoning"),
            ],
        )
        self.assertEqual(units(session.blocks, 0, True), [])
        session.append(
            session.epoch,
            [Segment([5], "assistant_text"), Segment([6], "tool_call", name="read", group="read-2")],
        )
        self.assertEqual(units(session.blocks, 0, False), [])
        fresh = units(session.blocks, 0, True)
        self.assertEqual([u.handle for u in fresh], ["b0002"])
        eligible = units(session.blocks, 5, True)
        picked = choose_units(eligible, 30, 5, 2, read_bonus=3.5, note_budget=0)
        self.assertEqual(picked, ["b0002"])
        session.zap(session.epoch, "after-answer", picked)
        self.assertEqual(session.tokens, [1] * 12 + [4] * 3 + [5, 6])

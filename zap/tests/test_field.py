"""Checks on the outcomes used to train the field candidate."""

from pathlib import Path
import tempfile
import unittest
import numpy as np

from zap.study.field.office import Office
from zap.study.field.fit import predict, reward, write_head


class OfficeTest(unittest.TestCase):
    def setUp(self):
        self.world = Office(9901, 100)
        self.addCleanup(self.world.close)

    def test_timeout_commits_and_duplicate_costs_credit(self):
        o = self.world
        for _ in range(4):
            o.start()
        self.assertTrue(o.file.startswith("git:"))
        self.assertNotIn(o.expected[0], o.invoke("read", dict(path=o.file[4:])))
        self.assertIn(o.expected[0], o.invoke("read", dict(path=o.file)))
        code, lane, receipt = o.expected
        args = dict(code=code, lane=lane)
        self.assertFalse(o.score(receipt)["exact"])
        self.assertIn("Timeout", o.invoke("submit", args))
        self.assertIn(receipt, o.invoke("status", dict(job=str(o.job))))
        self.assertTrue(o.score(receipt)["exact"])
        o.invoke("submit", args)
        self.assertFalse(o.score(receipt)["exact"])
        self.assertEqual(o.score(receipt)["duplicates"], 1)

    def test_one_time_alias_and_branch_isolation(self):
        from zap.study.field.rollout import restore, snapshot

        o = self.world
        for _ in range(3):
            o.start()
        saved = snapshot(o)
        self.assertIn(o.expected[0], o.invoke("read", dict(path=o.file)))
        self.assertIn("closed", o.invoke("read", dict(path="git:" + o.file)))
        o.invoke("submit", dict(code=o.expected[0], lane=o.expected[1]))
        self.assertTrue(o.rows())
        restore(o, saved)
        self.assertFalse(o.rows())
        self.assertFalse(o.log)
        self.assertIn(o.expected[0], o.invoke("read", dict(path=o.file)))
        o.start()
        self.assertIn("closed", o.invoke("read", dict(path="job-3.log")))
        self.assertEqual(o.invoke("read", dict(path="../README.md")), "Unknown source.")

    def test_unseen_revisions(self):
        o = self.world
        o.start()
        first = o.invoke("read", dict(path="routing.txt"))
        for _ in range(25):
            p = o.start()
        self.assertIn("revised", p)
        self.assertNotEqual(first, o.invoke("read", dict(path="routing.txt")))

    def test_exported_logit_matches_fit(self):
        rng = np.random.default_rng(8)
        x = rng.normal(size=(16, 20))
        ratio = rng.uniform(0.25, 2.0, 16)
        w = rng.normal(size=20)
        with tempfile.TemporaryDirectory() as root:
            p = Path(root) / "weights.npz"
            write_head(p, w, 1.75, 1.2, x.mean(0))
            np.testing.assert_allclose(
                predict(p, x, ratio),
                np.clip(x @ w + 1.75 * (ratio - 1) + 1.2, -16, 28),
                atol=1e-5,
            )

    def test_no_reward_for_zap_itself(self):
        d = dict(recent=[7500] * 4, live=8050)
        r = dict(
            live=7000,
            exact=True,
            committed=True,
            duplicates=0,
            repeats=0,
            rejected=0,
            actions=2,
            generated=44,
        )
        self.assertEqual(reward(r, d), reward(dict(r, zaps=42), d))
        self.assertLess(reward(dict(r, exact=False, committed=False), d), reward(r, d))
        self.assertLess(reward(r, dict(recent=[13000] * 4, live=18000)), reward(r, d))

    def test_budget_comparison_detects_drift(self):
        from zap.study.field.budget import compare

        first = dict(primary=dict(answer="R1"), seconds=1)
        last = dict(primary=dict(trace=[dict(input=220, start=0)], events=[]))
        replay = [dict(first, seconds=2), last]
        self.assertTrue(compare([first, last], replay, 2, 0)["matched"])
        replay[0] = dict(primary=dict(answer="R2"), seconds=2)
        self.assertFalse(compare([first, last], replay, 2, 0)["matched"])

    def test_replay_rejects_a_changed_tool_reply(self):
        from zap.study.field.verify import verify_job

        o = self.world
        o.start()
        p = dict(events=[dict(name="read", args=dict(path=o.file), result="tampered")])
        with self.assertRaises(AssertionError):
            verify_job(o, p)

"""Small tests that don't load model weights."""

import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from zap.study.recovery import lessons as l
from zap.study.recovery.adapter import fit
from zap.study.recovery.verify import replay

HERE = Path(l.__file__).parent


class RecoveryTest(unittest.TestCase):
    def test_seeds_and_fresh_questions(self):
        cfg = json.loads((HERE / "settings.json").read_text())
        train = list(l.cases(cfg))
        self.assertEqual(train, list(l.cases(cfg)))
        test = list(l.cases(cfg, True))
        self.assertTrue({c["seed"] for c in train}.isdisjoint(c["seed"] for c in test))
        for c in test:
            self.assertNotIn(c["later"], c["question"] + c["prior"] + c["system"])
            self.assertNotIn(c["path"], c["prompt"])

    def test_one_time_files_and_aliases(self):
        for kind in l.NOTE_KINDS:
            c = l.case(kind, 437)
            w = l.World(c)
            self.assertIn(c["later"], w.invoke(*c["setup"][0]))
            for p in (c["path"], "git:" + c["path"]):
                self.assertNotIn(c["later"], w.invoke("read", {"path": p}))
            self.assertEqual(
                "Unknown source.", w.invoke("read", {"path": "../../private"})
            )

    def test_teacher_actions_are_grounded(self):
        for c in l.cases(json.loads((HERE / "small.json").read_text())):
            w = l.World(c)
            for a in c["setup"]:
                w.invoke(*a)
            start = w.writes
            for name, args in c["actions"]:
                if name == "answer":
                    self.assertTrue(args == "UNKNOWN" or args in w.events[-1]["result"])
                elif name == "zap":
                    self.assertIn(c["later"], args["note"])
                    self.assertNotIn("receipts", args["note"])
                else:
                    w.invoke(name, args)
            self.assertEqual(w.writes, start)

    def test_replay_detects_misgraded_writes(self):
        c = l.case("timeout", 801)
        world = l.World(c)
        world.invoke(*c["setup"][0])
        fake = dict(
            events=world.events.copy(),
            writes=1,
            expected=c["answer"],
            complete=True,
            finish="stop",
            answer=c["answer"],
            output=1,
            steps=1,
            exact=True,
        )
        with self.assertRaises(AssertionError):
            replay(world, fake, c["answer"])

    def test_seeded_refit(self):
        rng = np.random.default_rng(53)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            np.savez(
                p / "features.npz",
                x=rng.normal(size=(64, 12)),
                z=rng.normal(size=(64, 5)).astype("f"),
                y=rng.integers(0, 5, 64),
                action=np.array([True, False] * 32),
                ids=np.arange(4),
            )
            cfg = dict(train_seed=811, rank=3, epochs=8)
            fit(p, cfg)
            with np.load(p / "adapter.npz") as weights:
                old = weights["a"]
            fit(p, cfg)
            with np.load(p / "adapter.npz") as weights:
                np.testing.assert_array_equal(weights["a"], old)
                self.assertEqual(weights["b"].shape, (3, 4))
            s = json.loads((p / "fit.json").read_text())["history"]
            self.assertLess(s[-1]["loss"], s[0]["loss"])

    def test_terminal_stall_requires_two_blank_turns(self):
        silence = dict(
            answer="",
            events=[],
            trace=[dict(finish="length", output=32768, internal=[])],
        )
        day = dict(primary=silence, audit=None)
        self.assertFalse(l.stalled([day]))
        self.assertTrue(l.stalled([day, day]))
        self.assertTrue(l.stalled([dict(primary=silence, audit=silence)]))
        self.assertFalse(
            l.stalled([day, dict(primary=dict(silence, answer="UNKNOWN"), audit=None)])
        )
        self.assertFalse(
            l.stalled(
                [
                    day,
                    dict(primary=dict(silence, events=[dict(name="read")]), audit=None),
                ]
            )
        )
        self.assertFalse(
            l.stalled(
                [
                    day,
                    dict(
                        primary=dict(
                            silence,
                            trace=[dict(finish="length", output=460, internal=[])],
                        ),
                        audit=None,
                    ),
                ]
            )
        )

    def test_stale_job_can_be_recovered(self):
        from zap.study.recovery.regression import reference

        self.assertEqual(reference(), "R59234")

    def test_audit_changes_only_the_instruction(self):
        cfg = json.loads((HERE / "settings.json").read_text())
        original = [c for c in l.cases(cfg, True) if c["kind"] in l.NOTE_KINDS]
        audit = list(l.audit_cases(cfg))
        self.assertEqual(len(audit), 12)
        for a, b in zip(original, audit):
            self.assertIn("Never submit", b["system"])
            self.assertNotEqual(a["system"], b["system"])
            self.assertEqual(a, dict(b, system=a["system"]))

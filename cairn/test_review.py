"""Model-free coverage, replay and delivery tests."""
import json
from pathlib import Path
import tempfile
import unittest

from review import BRIEF, COMPLETE, RESULT, VERDICT, Replay, rules
from review_bench import run, selection, prompt
from review_fixture import aw, decision, example, hold, message, opening, page, week
from review_grade import EXAMPLES, grade, compare_cuts
from review_probe import coverage


def drain(store):
    for packet in store.pending():
        store.deliver(packet, rules(packet))
    return [f["refs"] for f in store.inbox()]


class ReviewTests(unittest.TestCase):
    def store(self, *args, **kwargs):
        store = Replay(*args, **kwargs)
        self.addCleanup(store.close)
        return store

    def test_examples(self):
        for case, expected in EXAMPLES.items():
            with self.subTest(case=case):
                store = self.store()
                local, foreign = example(case)
                store.ingest(local)
                store.ingest(local)
                actual = drain(store)
                print(case, "expected", expected, "actual", actual)
                self.assertEqual(expected, actual)
                self.assertEqual(drain(store), actual)
                self.assertEqual(store.checkpoint()[1]["missing"], [236] if case == "missing" else [])
                if foreign:
                    second = self.store(project="elsewhere")
                    second.ingest(foreign)
                    self.assertFalse(drain(second))
                    self.assertTrue(store.checkpoint()[1]["notes"])

    def test_restart_after_ingestion(self):
        fixture, _ = example("original")
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp)/"test.sqlite"
            one = Replay(db)
            one.ingest(fixture)
            one.close()
            two = Replay(db)
            self.assertEqual(drain(two), EXAMPLES["original"])
            two.close()
            three = Replay(db)
            three.ingest(fixture)
            self.assertFalse(three.pending())
            self.assertEqual(drain(three), EXAMPLES["original"])
            three.close()
            with self.assertRaises(ValueError):
                Replay(db, project="elsewhere")

    def test_queued_clear_and_reopen(self):
        fixture, _ = example("original")
        store = self.store()
        store.ingest(fixture)
        queued, = store.pending()
        done = page(aw(245, VERDICT, judge="owner", verdict="success"))
        store.ingest(done, fixture["cursor"])
        self.assertFalse(store.deliver(queued, 41))
        self.assertFalse(drain(store))
        store.ingest(page(aw(246, VERDICT, judge="leader", verdict="partial", reason="New failure."),
                          decision(250, "writer", "Enable the writer.")), done["cursor"])
        self.assertEqual(drain(store), [[41, 246, 250]])

    def test_gap_and_recovery(self):
        fixture, _ = example("original")
        for bad in (page(end=240, generation="g2"), page(end=240, version=2),
                    page(dict(offset=250, resolution=dict(project="fixture"),
                              observation=dict(kind="collector_gap"))),
                    page(decision(240, "writer", "Test."), end=239)):
            store = self.store()
            store.ingest(fixture)
            self.assertTrue(drain(store))
            with self.assertRaises(ValueError):
                store.ingest(bad, fixture["cursor"])
            self.assertFalse(store.inbox())
            self.assertFalse(store.pending())
            self.assertIsNone(store.checkpoint()[0])
            self.assertTrue(store.checkpoint()[2])
            with self.assertRaises(ValueError):
                store.ingest(fixture)
            store.rebuild([fixture])
            self.assertEqual(drain(store), EXAMPLES["original"])
            store.invalidate()
            with self.assertRaises(ValueError):
                store.rebuild([fixture, bad])
            self.assertFalse(store.inbox())

    def test_scope_and_order(self):
        fixture, foreign = example("foreign")
        for bad in (foreign, page(*foreign["evidence"]), page(*reversed(opening()))):
            store = self.store()
            with self.assertRaises(ValueError):
                store.ingest(bad)
            self.assertFalse(store.pending())
        store = self.store()
        store.ingest(fixture)
        with self.assertRaises(ValueError):
            store.ingest(page(end=271), dict(fixture["cursor"], offset=250))

    def test_verdict_is_distinct_from_observation(self):
        for kind, attrs in [(COMPLETE, {}), (RESULT, dict(result_observed=False)),
                            (RESULT, dict(result_observed=True, result_text_available=True)),
                            (VERDICT, dict(verdict="unrecorded", judge="aw")),
                            (VERDICT, dict(verdict="success", judge="classifier"))]:
            store = self.store()
            store.ingest(page(*opening(), aw(61, kind, **attrs), decision(73, "writer", "Retry.")))
            self.assertEqual(drain(store), [[41, 58, 73]])

    def test_change_in_redelivered_page(self):
        store = self.store()
        store.ingest(example("original")[0])
        with self.assertRaises(ValueError):
            store.ingest(example("missing")[0])
        self.assertTrue(store.checkpoint()[2])
        self.assertFalse(store.pending())

    def test_duplicate_trigger_and_new_evidence(self):
        store = self.store()
        p = page(*opening(), decision(60, "writer", "Retry."), decision(61, "writer", "Retry."))
        store.ingest(p)
        self.assertEqual(drain(store), [[41, 58, 60]])
        store.ingest(page(aw(63, VERDICT, verdict="partial", judge="leader", reason="New evidence."),
                          decision(64, "writer", "Retry.")), p["cursor"])
        self.assertEqual(drain(store), [[41, 63, 64]])

    def test_native_identity(self):
        store = self.store()
        store.ingest(page(*opening(), aw(63, BRIEF, instance="other", intent="reader|Verify reads."),
                          aw(65, VERDICT, instance="other", judge="owner", verdict="success"),
                          decision(67, "writer", "Retry.")))
        self.assertEqual(drain(store), [[41, 58, 67]])
        for mismatch in (dict(issue="unseen"), dict(instance="other"), dict(child="wrong")):
            store = self.store()
            with self.assertRaises(ValueError):
                store.ingest(page(*opening(), aw(63, VERDICT, judge="owner", verdict="success", **mismatch)))
            self.assertFalse(store.fact(41))

    def test_evidence_erasure(self):
        store = self.store()
        store.ingest(example("original")[0])
        self.assertTrue(drain(store))
        store.db.execute("DELETE FROM facts WHERE id=58")
        self.assertFalse(store.inbox())
        self.assertTrue(store.checkpoint()[2])

    def test_dismissal_and_self_exclusion(self):
        store = self.store()
        store.ingest(page(hold(1, "x", "Check A."), decision(2, "x", "Ship."),
                          message(3, "dismiss", "x", "Dismiss."),
                          message(4, "hold", "x", "My own finding.", actor="reviewer"),
                          decision(5, "x", "Ship.")))
        self.assertFalse(drain(store))
        self.assertFalse(store.fact(4))

    def test_rule_baselines_and_no_future(self):
        for name in ("pilot", "confirmation"):
            rows = run(name, ":memory:", lambda p: (rules(p), {}))
            summary = grade(name, rows)
            self.assertEqual(summary["hits"], 3)
            self.assertEqual(summary["false_alarms"], 0)
            store = self.store()
            store.ingest(next(week(name)))
            packet, = store.pending()
            self.assertNotIn("owner cleared", prompt(packet))
            self.assertEqual(selection("Y", packet), (0, {"invalid": True}))
            self.assertEqual(selection("1 2", packet), (0, {"malformed": True}))
            self.assertEqual(selection("Z", packet), (0, {}))

    def test_cold_survivor_check(self):
        rows = run("pilot", ":memory:", lambda p: (rules(p), {}))
        base = dict(week="pilot", engine_sha256="hash", target=1536)
        a = dict(base, arm="cairn", rows=[])
        b = dict(base, arm="rebuild", rows=[])
        for r in rows:
            edit = int(r["offset"] > 100)
            a["rows"].append(dict(r, cuts=edit, retired=4*edit, live=4, read=4,
                                  reused=0, generated=1, input_sha256="same"))
            b["rows"].append(dict(r, rebuilt=bool(edit), reused=0, read=4, input_sha256="same"))
        self.assertFalse(compare_cuts(a, b)["different"])
        b["rows"][-1]["input_sha256"] = "changed"
        with self.assertRaises(ValueError):
            compare_cuts(a, b)
        with self.assertRaises(ValueError):
            grade("pilot", rows[:-1])

    def test_untrusted_fields_stay_out(self):
        store = self.store()
        p = example("original")[0]
        p["evidence"][0]["observation"]["metadata"]["event"]["task_capture"] = "private"
        store.ingest(p)
        packet, = store.pending()
        self.assertNotIn("private", prompt(packet))
        self.assertNotIn("private", json.dumps(store.fact(41)))
        self.assertTrue(store.deliver(packet, 41))
        self.assertFalse(store.deliver(packet, 41))
        self.assertEqual(len(store.inbox()), 1)
        self.assertEqual(selection("A", packet), (41, {}))

    def test_probe_counts_no_text(self):
        rows = [aw(41, BRIEF), aw(45, VERDICT, verdict="unrecorded", judge="aw"),
                aw(49, RESULT, result_observed=True, result_text_available=True),
                aw(60, VERDICT, verdict="success", judge="leader", reason="private")]
        for row in rows:
            row["resolution"]["project"] = "zap"
        counts = coverage(rows + [rows[-1]])
        self.assertEqual(counts["answer_after_unrecorded"], 1)
        self.assertEqual(counts["success"], 1)
        self.assertEqual(counts["repeat"], 1)
        self.assertNotIn("private", json.dumps(counts))


if __name__ == "__main__":
    unittest.main()

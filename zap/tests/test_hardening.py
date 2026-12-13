import unittest
import re
import json

from zap.study.work_orders import CODE, HELD, Order
from zap.study.workshop import JOBS, Workshop


class HardeningTests(unittest.TestCase):
    def test_every_route_reaches_its_ground_truth_by_visible_rules(self):
        from zap.study.retention_challenge import CHALLENGE, PRACTICE

        for job in (*HELD, *PRACTICE, *CHALLENGE[:2]):
            with self.subTest(job=job.name):
                w = Order(job)
                path = w.first
                chosen = []
                while path != "FINISHED":
                    page = w.call("read", {"path": path})
                    lines = [s for s in page.splitlines() if "| clearance CK-" in s]
                    self.assertEqual(len(lines), 5)
                    kind = job.modes[len(chosen) % len(job.modes)]
                    if kind == "blind":
                        ticket = re.search(r"read selection ([^.]+\.txt)", page)[1]
                        select = w.call("read", {"path": ticket})
                        drawer = int(re.search(r"drawer (\d+)", select)[1])
                        self.assertIn("closed", w.call("read", {"path": path}))
                        row = next(
                            s for s in lines if s.startswith(f"drawer {drawer} ")
                        )
                    elif kind == "freight":
                        row = min(
                            (s for s in lines if int(s.split()[1]) >= 50),
                            key=lambda s: int(s.split()[4]),
                        )
                    elif kind == "balance":
                        row = next(s for s in lines if s.split()[1] != s.split()[4])
                    elif kind == "window":
                        row = next(
                            s
                            for s in lines
                            if int(s.split()[1].split(":")[0]) <= 8
                            and int(s.split()[4].split(":")[0]) >= 10
                        )
                    elif kind == "revision":
                        row = max(
                            (s for s in lines if "status signed" in s),
                            key=lambda s: int(s.split()[1]),
                        )
                    else:
                        row = min(
                            (s for s in lines if "status open" in s),
                            key=lambda s: int(s.split()[1]),
                        )
                    chosen.append(CODE.search(row)[0])
                    path = row.split()[-1]
                    if job.file_changes:
                        w.call(
                            "submit", {"station": len(chosen), "clearance": chosen[-1]}
                        )
                    self.assertLessEqual(len(chosen), job.stages)
                self.assertTrue(w.score(" ".join(chosen))["exact"])
                old = w.index[w.rev_key]
                w.change_shift()
                self.assertNotIn(w.revised, w.call("read", {"path": old}))
                self.assertIn(w.revised, w.call("read", {"path": w.index[w.rev_key]}))

    def test_workshop_checks_effects_of_actions(self):
        for job in JOBS:
            w = Workshop(job)
            self.assertFalse(w.score("Everything passed")["exact"])
            board = w.call("read", {"path": w.first})
            if w.mode == "inventory":
                stock = json.loads(board.split("Opening counts: ")[1])
                for n in w.names:
                    row = next(
                        s
                        for s in w.call("read", {"path": n + ".txt"}).splitlines()
                        if s.startswith("POSTED")
                    )
                    _, item, amount = row.split(" | ")
                    stock[item] += int(amount)
                w.call("close_books", stock)
            elif w.mode == "calendar":
                available = set(w.slots)
                for n in w.names:
                    row = next(
                        s
                        for s in w.call("read", {"path": n + ".txt"}).splitlines()
                        if s.startswith("AVAILABLE")
                    )
                    available.intersection_update(row.split(": ")[1].split())
                self.assertEqual(len(available), 2)
                earliest, alternate = sorted(available)
                self.assertIn("revised", w.call("reserve", {"slot": earliest}))
                self.assertIn(earliest, w.call("read", {"path": "late-change.txt"}))
                w.call("reserve", {"slot": alternate})
            else:
                for n in w.names:
                    text = w.call("read", {"path": n + ".txt"})
                    profile = re.search(r"Approved profile: (sheet-\d+)", text)[1]
                    w.call("configure", {"job": n, "profile": profile})
                    w.call("proof", {"job": n})
            self.assertTrue(w.score("Complete")["exact"])

    def test_progress_file_contains_only_agent_entries_and_freezes_at_handoff(self):
        from zap.study.shift_notes import ProgressFile

        order = ProgressFile(HELD[0])
        self.assertEqual(order.call("read", {"path": "progress.txt"}), "(empty)")
        order.call("append", {"line": "1. certificate-7 from source.txt"})
        self.assertEqual(
            order.call("read", {"path": "./progress.txt"}),
            "1. certificate-7 from source.txt",
        )
        order.change_shift()
        order.call("append", {"line": "later entry"})
        self.assertEqual(order.work_notes, ["1. certificate-7 from source.txt"])
        self.assertIn("later entry", order.call("read", {"path": "progress.txt"}))
        self.assertEqual(order.work_reads, 2)

    def test_retention_training_waits_for_the_ticket_and_the_filing(self):
        from zap.study.retention_challenge import PRACTICE, RetentionRecorder

        order = Order(PRACTICE[0])
        recorder = object.__new__(RetentionRecorder)
        recorder.order, recorder.part, recorder.private_steps = order, "work", 0
        source = order.first
        order.call("read", {"path": source})
        self.assertEqual(recorder.target("", 0), (1, "hold_for_ticket"))
        order.call("read", {"path": order.blind_tags[source]})
        chosen = order.expected[0]
        self.assertEqual(recorder.target(chosen, 0), (2, "carry_single_source"))
        order.call("submit", {"station": 1, "clearance": chosen})
        self.assertEqual(recorder.target(chosen, 2), (0, "finished_lookup"))

    def test_grade_the_requested_route_separately_from_rejected_alternatives(self):
        from zap.study.work_orders import delivered_clearances

        expected = ["CK-ABC123", "CK-DEF456"]
        explanation = "\nThe draft CK-OLD000 was ignored."
        self.assertTrue(
            delivered_clearances("1. CK-ABC123\n2. CK-DEF456" + explanation, expected)
        )
        self.assertFalse(
            delivered_clearances("1. CK-DEF456\n2. CK-ABC123" + explanation, expected)
        )

    def test_numbered_handoff_scores_each_claim_despite_explanatory_codes(self):
        from zap.study.work_orders import reviewed_fields

        truth = ["RV-ABC123", "RV-XYZ123", "RV-DEF456", "UNKNOWN"]
        answer = (
            "1. Original: RV-ABC123\n2. UNKNOWN. The retired file showed RV-OLD111.\n"
            "3. Transfer: RV-DEF456\n4. Missing receipt: UNKNOWN"
        )
        self.assertEqual(reviewed_fields(answer, truth), [True, False, True, True])
        self.assertEqual(
            reviewed_fields("RV-ABC123 RV-XYZ123 RV-DEF456 UNKNOWN", truth), [True] * 4
        )

    def test_output_update_changes_only_selected_vocabulary_rows(self):
        import mlx.core as mx
        import mlx.nn as nn
        import numpy as np
        from zap.action_lora import ActionLoRA
        from omlx.patches.inkling2.model import _linear

        base = nn.Linear(16, 32, bias=False)
        h = mx.ones((1, 3, 16))
        layer = ActionLoRA(
            base, np.ones((16, 2), dtype="f"), np.eye(2, dtype="f"), np.array([3, 15])
        )
        delta = np.array(layer(h) - _linear(base, h))
        np.testing.assert_allclose(delta[..., [3, 15]], 16, rtol=1e-5)
        np.testing.assert_array_equal(np.delete(delta, [3, 15], axis=-1), 0)

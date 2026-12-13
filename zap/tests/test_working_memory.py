"""Regression cases from the long-running DSH dashboard session."""

from pathlib import Path
from tempfile import TemporaryDirectory
import os
import unittest

from transformers import AutoTokenizer

from zap.chat import Chat, END, EOS, MODEL, TEXT
from zap.checkpoint import Checkpoints
from zap.ledger import Conflict
from zap.session import Session
from zap.tests.test_checkpoint import SavedNative
from zap.tests.test_zap import tool
from zap.working_memory import WorkingMemory


class AutonomyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(
            os.environ.get("INKLING_ZAP_TEST_CHECKPOINT") or Path.home()
            / "Library/Application Support/Zap/models/Inkling-2-Mini"
        )
        if not path.exists():
            raise unittest.SkipTest("requires the installed Inkling tokenizer")
        cls.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)

    def new_chat(self):
        self.backend = SavedNative(self.tokenizer)
        session = Session(self.backend, None, limit=65536)
        self.addCleanup(session.close)
        return Chat(session, self.tokenizer, autonomous=True)

    def setUp(self):
        self.chat = self.new_chat()
        self.inputs = [
            {"role": "system", "content": "target length: low"},
            {"role": "user", "content": "Build a dashboard and verify it."},
        ]

    def step(self, *outputs):
        self.backend.outputs = iter([x + EOS for x in outputs])
        answer, _, _ = self.chat.complete(
            self.inputs, [], "low", 3000, 0, 1, lambda: False, suffix=True
        )
        self.inputs = []
        return answer

    def external(self, name, result, *prior):
        answer = self.step(*prior, tool(name, {"path": "dashboard"}))
        self.inputs = [
            {
                "role": "tool",
                "tool_call_id": answer["tool_calls"][0]["id"],
                "content": result,
            }
        ]

    def test_exhausted_trial_cannot_start_a_followup(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from zap.chat import THINK
        from zap.tests.test_zap import FakeNative
        from zap.study.autonomy import run

        class Limited(FakeNative):
            def generate(self, *args, **kwargs):
                response = super().generate(*args, **kwargs)
                response.reason = "length"
                return response

        engine = Limited(self.tokenizer, [MODEL + THINK + "Checking"])
        with redirect_stdout(StringIO()):
            result = run(engine, "high", "low", 6, 1)
        self.assertEqual(result["main_finish"], "length")
        self.assertEqual(result["main_steps"], 1)
        self.assertFalse(result["exact"])
        self.assertNotIn("audit_answer", result)

    def test_conflicting_targets_are_a_client_error_before_generation(self):
        self.inputs.insert(0, {"role": "system", "content": "target length: high"})
        with self.assertRaisesRegex(Conflict, "conflicting system target"):
            self.step(MODEL + TEXT + "unreachable" + END)
        self.assertFalse(self.chat.session.tokens)

    def test_no_fallback_when_inkling_keeps_working_over_target(self):
        for _ in range(12):
            self.external("bash", " log" * 2300)
        self.assertGreater(len(self.chat.session.tokens), 3 * 8192)
        self.assertEqual(self.chat.model_zap_requests, 0)
        self.assertEqual(self.chat.session.retired_tokens, 0)
        self.assertEqual(self.backend.zaps, 0)
        self.assertGreater(self.chat.memory.repeats, 0)

    def test_human_choice_and_milestone_survive_range_zap_restart_and_repetition(self):
        self.external("ask_user_question", "Gap finder plus digest")
        self.external("write", "Wrote server.mjs")
        self.external("bash", "17 Code and 17 Cowork, test passed")
        cutoff = self.chat.session.next_id()
        note = "server.mjs tested. Both counts 17. Next register it."
        self.external(
            "skill", "Instructions", tool("zap", {"through": cutoff, "note": note})
        )
        session = self.chat.session
        self.assertEqual(session.retired_tokens, self.chat.model_zap_tokens)
        self.assertGreater(session.retired_tokens, 0)
        self.assertFalse(session.block(cutoff).spans)
        human = [b for b in session.blocks.values() if b.name == "ask_user_question"]
        self.assertEqual(len(human), 2)
        for b in human:
            self.assertTrue(b.spans)
            with self.assertRaises(Conflict):
                self.chat.zap(session.epoch, b.id, [b.id])
        self.external("skill", "Instructions")
        with TemporaryDirectory() as root:
            store = Checkpoints(root, "unit")
            store.save("session", self.chat, {}, 0)
            self.chat = self.new_chat()
            store.restore("session", self.chat)
        self.external("program_register", "OK")
        self.assertEqual(self.chat.memory.note, note)
        self.assertEqual(self.chat.memory.repeats, 1)
        text = self.chat.decode(self.chat.session.tokens)
        self.assertIn("Gap finder plus digest", text)
        self.assertIn("identical data", text)
        self.assertIn(note, text)
        self.assertEqual(self.chat.memory.target, 8192)

    def test_keep_holds_the_whole_pair_and_rejected_zap_cannot_change_note(self):
        self.external("read", "only copy")
        first = self.chat.session.next_id()
        self.external("bash", "done")
        end = self.chat.session.next_id()
        self.step(
            tool(
                "zap", {"through": end, "keep": [first], "note": "Keep table for join."}
            ),
            tool("zap", {"through": "b9999", "note": "wrong"}),
            MODEL + TEXT + "OK" + END,
        )
        self.assertEqual(self.chat.memory.note, "Keep table for join.")
        self.assertFalse(self.chat.session.block(end).spans)
        self.assertTrue(
            all(b.spans for b in self.chat.session.blocks.values() if b.name == "read")
        )
        self.assertEqual(self.chat.memory.notes, 1)
        self.assertEqual(self.chat.model_zap_commits, 1)

    def test_note_alone_does_not_evict(self):
        self.step(tool("zap", {"note": "Tests passed."}), MODEL + TEXT + "OK" + END)
        self.assertEqual(self.chat.memory.note, "Tests passed.")
        self.assertEqual(self.chat.session.retired_tokens, 0)

    def test_change_in_result_is_new_evidence(self):
        mem = WorkingMemory()
        for data in ["failed", "passed"]:
            mem.remember_call(
                {"id": "a", "function": {"name": "check", "arguments": {}}}
            )
            self.assertEqual(mem.observe("a", "check", data), "")

    def test_repeated_ranges_reclaim_old_zaps_and_their_end_markers(self):
        # Force retired blocks and old receipts to leave the in-memory indexes.
        self.chat.session.max_blocks = 28
        self.chat.session.max_operations = 12
        self.external("bash", "first result")
        end = self.chat.session.next_id()
        for i in range(25):
            self.external(
                "bash", str(i), tool("zap", {"through": end, "note": f"Done {i}."})
            )
            end = self.chat.session.next_id()
        s = self.chat.session
        self.assertEqual(
            sum(1 for b in s.blocks.values() if b.spans and b.name == "zap"), 2
        )
        self.assertFalse(
            any(b.kind == "framing" and b.spans for b in s.blocks.values())
        )
        self.assertEqual(self.chat.model_zap_commits, 25)
        self.assertGreater(s.issued_blocks, s.max_blocks)
        self.assertEqual(sum(bool(b.spans) for b in s.blocks.values()), 6)
        self.assertEqual(s.retired_tokens, self.chat.model_zap_tokens)

    def test_old_checkpoint_restores_without_its_policy(self):
        from types import SimpleNamespace

        backend = SavedNative(self.tokenizer)
        s = Session(backend, None)
        self.addCleanup(s.close)
        old = Chat(s, self.tokenizer)
        old.length_policy = SimpleNamespace(label="high", history=[41000], boundary=10)
        with TemporaryDirectory() as root:
            store = Checkpoints(root, "old")
            store.save("prior", old, {}, 0)
            store.restore("prior", self.chat)
        self.assertIsNone(self.chat.length_policy)
        self.assertEqual(self.chat.memory.target, 65536)
        self.assertEqual(list(self.chat.memory.history), [41000])

    def test_mixed_call_range_keeps_pending_group(self):
        from zap.session import Segment

        s = self.chat.session
        s.append(
            0,
            [
                Segment([1], "tool_call", name="read", group="pending"),
                Segment([2], "reasoning"),
                Segment([3], "assistant_text"),
            ],
        )
        keys, _ = self.chat.memory.select(s, {"through": "b0003"}, {"pending"})
        self.assertEqual(keys, ["b0002", "b0003"])
        with self.assertRaises(Conflict):
            self.chat.memory.select(s, {"through": "b0001"}, {"pending"})

    def test_repeat_alert_shows_only_latest_note_after_restore(self):
        memory = self.chat.memory
        memory.configure([], 65536)
        memory.save_note("Old plan")
        memory.save_note("Verified. Next register.")
        snapshot = memory.snapshot()
        self.assertNotIn("prior_notes", snapshot)
        snapshot["prior_notes"] = ["Old plan"]
        restored = WorkingMemory()
        restored.restore(snapshot, 65536)
        warning = restored.notice(self.chat.session, [], ["same read"])
        self.assertIn("same read", warning)
        self.assertNotIn("Old plan", warning)
        self.assertIn("Verified. Next register.", warning)

import io
import unittest
from unittest.mock import patch

import numpy as np
from transformers import AutoTokenizer

from zap.chat import EOS, Chat
from zap.evidence_policy import EvidencePolicy
from zap.session import Segment, Session
from zap.study.core import RUNTIME
from zap.study.performance_cases import HEAD, OUT
from zap.tests.test_zap import FakeNative, tool


class EvidencePolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = RUNTIME / "models/Inkling-2-Mini"
        if not root.exists() or not (OUT / "line-ranker.json").is_file():
            raise unittest.SkipTest(
                "local Inkling tokenizer and fitted study weights required"
            )
        cls.tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True)

    def test_long_tool_loop_retires_older_work_before_the_first_answer(self):
        # This legacy policy consumes only the projection of three prompt
        # vectors. Reproduce those three scores without shipping model states.
        w = np.load(HEAD)["projection"]
        scores = np.array([2.1199097633361816, 0.011514272540807724, -2.1314241886138916])
        embeddings = np.outer(scores, w) / (w @ w)
        calls = [tool("bash", {"command": "pwd"}) + EOS] * 11
        engine = FakeNative(self.tokenizer, calls)
        with patch("zap.length_policy.prompt_embeddings", return_value=embeddings):
            policy = EvidencePolicy(engine, HEAD, OUT / "line-ranker.json")
        session = Session(engine, None, limit=180224)
        chat = Chat(session, self.tokenizer, length_policy=policy)
        tools = [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}]
        messages = [{"role": "system", "content": "target length: med"},
                    {"role": "user", "content": "Keep using tools."}]
        latest = None
        retired_pairs = []
        for _ in calls:
            answer, finish, _ = chat.complete(messages, tools, "high", 100, 0., 1., lambda: False)
            self.assertEqual(finish, "tool_calls")
            pending = answer["tool_calls"][0]["id"]
            if latest:
                just_read = [b for b in session.blocks.values() if b.group == latest]
                self.assertEqual({b.kind for b in just_read}, {"tool_call", "tool_result"})
                self.assertTrue(all(b.spans for b in just_read))
                retired_pairs.append(just_read)
            self.assertTrue(any(b.group == pending and b.spans for b in session.blocks.values()))
            messages.extend([answer, {"role": "tool", "tool_call_id": pending,
                                      "content": " file" * 9000}])
            latest = pending
        self.assertGreater(session.retired_tokens, 40000)
        self.assertLess(len(session.tokens), 2 * 32768)
        self.assertTrue(any(all(not session.blocks[b.id].spans for b in pair) for pair in retired_pairs))
        self.assertEqual(session.state, session.tokens)

    def test_excerpt_budget_ancestry_and_explicit_deletion(self):
        engine = FakeNative(self.tokenizer)
        dim = np.load(HEAD)["projection"].shape[0]
        with patch(
            "zap.length_policy.prompt_embeddings", return_value=np.zeros((3, dim))
        ):
            policy = EvidencePolicy(engine, HEAD, OUT / "line-ranker.json")
        session = Session(engine, io.StringIO())
        codec = Chat(None, self.tokenizer)
        policy.capacity = 116
        origins = []
        for day in range(8):
            group = f"call-{day}"
            body = (
                f"Juniper | One-time exception, expires at close = {700111 + day}\n"
                f"Juniper | Permanent archive file = leaf-{day}.txt\n"
                f"Juniper | Ordinary meter count = {900122 + day}\n"
            )
            framed = codec._framed({"role": "tool", "name": "read", "content": body})
            session.append(
                session.epoch,
                [
                    Segment([11], "tool_call", name="read", group=group),
                    Segment(framed, "tool_result", name="read", group=group),
                ],
            )
            key = next(reversed(session.blocks))
            origins.append(key)
            policy.retire(session, [key])
            notes = [
                b
                for b in session.blocks.values()
                if b.kind == "evidence_note" and b.spans
            ]
            self.assertEqual(notes[-1].name, key)
            self.assertLessEqual(sum(b.size for b in notes), policy.capacity)
            self.assertFalse(session.blocks[key].spans)
            a, z = notes[-1].spans[0]
            actual = codec.decode(session.tokens[a:z])
            self.assertIn(str(700111 + day), actual)
            self.assertIn(f"leaf-{day}.txt", actual)
            self.assertNotIn(str(900122 + day), actual)
            self.assertTrue(
                all(c.handle != notes[-1].id for c in policy.candidates(session))
            )
        self.assertNotIn(origins[0], [b.name for b in notes])
        session.zap(session.epoch, "explicit", [notes[-1].id])
        self.assertFalse(session.blocks[notes[-1].id].spans)
        self.assertEqual(session.state, session.tokens)

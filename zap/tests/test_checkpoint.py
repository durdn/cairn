"""The HTTP handoff is the commit boundary, including retries and failures."""

import errno
import json
import time
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from transformers import AutoTokenizer
from zap.chat import MODEL, TEXT, END, EOS
from zap.checkpoint import Checkpoints
from zap.service import create_app, MODEL as ROUTE
from zap.tests.test_zap import FakeNative, tool


class SavedNative(FakeNative):
    def freeze(self, state, put, **pages):
        return put(json.dumps(state).encode())

    def thaw(self, record, get, length):
        state = json.loads(get(record))
        assert len(state) == length
        return state


class CheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import os

        path = Path(
            os.environ.get("INKLING_ZAP_TEST_CHECKPOINT")
            or Path.home()
            / "Library/Application Support/Zap/models/Inkling-2-Mini"
        )
        if not path.is_dir():
            raise unittest.SkipTest("Inkling tokenizer unavailable")
        cls.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.store = Checkpoints(folder.name, "pinned")
        self.headers = {"Authorization": "Bearer cap", "X-Inkling-Chat": "A"}

    def client(self, *outputs, store=None, ttl=300):
        model = SavedNative(self.tokenizer, outputs)
        return TestClient(
            create_app(
                lambda: model,
                None,
                "cap",
                web_sessions=True,
                ttl=ttl,
                checkpoints=self.store if store is None else store,
            ),
            raise_server_exceptions=False,
        )

    def post(self, c, items, parent=None, headers=None):
        return c.post(
            "/v1/responses",
            headers=headers or self.headers,
            json={
                "model": ROUTE,
                "input": items,
                **({"previous_response_id": parent} if parent else {}),
            },
        )

    def test_resumed_question_retries_isolation_delete_and_disk_error(self):
        with self.client(tool("ask_user_question", {"question": "Dock?"}) + EOS) as c:
            q = self.post(c, "Dispatch")
            self.assertEqual(q.status_code, 200, q.text)
            q = q.json()
            call = q["output"][0]["call_id"]
            state = c.get("/v1/zap/session", headers=self.headers).json()
            parent = q["id"]
        reply = [{"type": "function_call_output", "call_id": call, "output": "17"}]
        with self.client(MODEL + TEXT + "Discarded attempt" + END + EOS) as c:
            self.assertEqual(self.post(c, "Dispatch").json(), q)
            self.assertEqual(
                self.post(
                    c, reply, parent, {**self.headers, "X-Inkling-Chat": "B"}
                ).status_code,
                409,
            )
            self.assertEqual(self.post(c, reply, "resp_stale").status_code, 409)

            def full_disk(engine, state, put, **pages):
                put(b"uncommitted replacement chunk")
                raise OSError(errno.ENOSPC, "disk full")

            with patch.object(SavedNative, "freeze", full_disk):
                self.assertEqual(self.post(c, reply, parent).status_code, 507)
            with sqlite3.connect(self.store.path("A")) as db:
                self.assertEqual(
                    db.execute(
                        "SELECT count(*) FROM chunks WHERE data=?",
                        (b"uncommitted replacement chunk",),
                    ).fetchone()[0],
                    0,
                )
            self.assertEqual(
                c.get("/v1/zap/session", headers=self.headers).json(), state
            )
        with self.client(MODEL + TEXT + "Dock 17" + END + EOS) as c:
            good = self.post(c, reply, parent)
            self.assertEqual(good.status_code, 200, good.text)
            self.assertEqual(good.json()["output"][0]["content"][0]["text"], "Dock 17")
            self.assertEqual(self.post(c, reply, parent).json(), good.json())
        with self.client() as c:
            self.assertEqual(self.post(c, reply, parent).json(), good.json())
            self.assertEqual(
                c.delete(
                    "/v1/zap/session/" + state["session"], headers=self.headers
                ).status_code,
                200,
            )
            self.assertEqual(self.post(c, reply, parent).status_code, 409)

    def test_chat_completion_tool_id_and_zap_receipt_survive_eviction(self):
        user = {"role": "user", "content": "Read a file"}
        payload = {"model": ROUTE, "messages": [user]}
        endpoint = "/v1/chat/completions"
        with self.client(
            tool("read", {"path": "x"}) + EOS, MODEL + TEXT + "OK" + END + EOS
        ) as c:
            first = c.post(endpoint, headers=self.headers, json=payload).json()
            msg = first["choices"][0]["message"]
            call = msg["tool_calls"][0]["id"]
            self.assertEqual(
                c.post(endpoint, headers=self.headers, json=payload).json(), first
            )
            payload["messages"].extend(
                [
                    msg,
                    {"role": "tool", "tool_call_id": call, "content": "file contents"},
                ]
            )
            self.assertEqual(
                c.post(endpoint, headers=self.headers, json=payload).status_code, 200
            )
            state = c.get("/v1/zap/session", headers=self.headers).json()
            block = next(b["id"] for b in state["blocks"] if b["kind"] == "tool_result")
            path = "/v1/zap/session/" + state["session"] + "/zap"
            op = {
                "operation_id": "drop",
                "expected_epoch": state["epoch"],
                "block_ids": [block],
            }
            receipt = c.post(path, headers=self.headers, json=op).json()
            self.assertGreater(receipt["tokens_removed"], 0)
        with self.client() as c:
            self.assertEqual(
                c.post(path, headers=self.headers, json=op).json(), receipt
            )
            self.assertEqual(
                c.get("/v1/zap/session", headers=self.headers).json()["retired_tokens"],
                receipt["tokens_removed"],
            )

    def test_archived_handles_and_receipts_span_multiple_restarts(self):
        from zap.chat import Chat
        from zap.session import Session, Segment

        def open_chat():
            session = Session(SavedNative(self.tokenizer), None)
            session.max_blocks = 2
            session.max_operations = 1
            self.addCleanup(session.close)
            return Chat(session, self.tokenizer)

        chat = open_chat()
        receipt = {}
        for i in range(1, 5):
            block = f"b{i:04d}"
            s = chat.session
            s.append(s.epoch, [Segment([i], "reasoning")])
            receipt[i] = s.zap(s.epoch, str(i), [block])
            self.store.save("archived", chat, {}, i - 1)
            chat = open_chat()
            self.store.restore("archived", chat)
        self.assertEqual(chat.session.history.block("b0001").kind, "reasoning")
        for i in receipt:
            self.assertEqual(chat.session.zap(0, str(i), [f"b{i:04d}"]), receipt[i])

    def test_idle_timeout_releases_memory_and_still_accepts_the_answer(self):
        with self.client(
            tool("ask_user_question", {"question": "Which dock?"}) + EOS,
            MODEL + TEXT + "17" + END + EOS,
            ttl=1,
        ) as c:
            q = self.post(c, "Ask me").json()
            time.sleep(1.25)
            reply = [
                {
                    "type": "function_call_output",
                    "call_id": q["output"][0]["call_id"],
                    "output": "17",
                }
            ]
            with patch.object(
                SavedNative, "thaw", autospec=True, side_effect=SavedNative.thaw
            ) as restore:
                response = self.post(c, reply, q["id"])
                self.assertEqual(response.status_code, 200, response.text)
                restore.assert_called_once()

    def test_corrupt_or_incompatible_checkpoint_fails_closed(self):
        with self.client(MODEL + TEXT + "OK" + END + EOS) as c:
            self.assertEqual(self.post(c, "Hi").status_code, 200)
        with self.client(store=Checkpoints(self.store.root, "different weights")) as c:
            self.assertEqual(
                c.get("/v1/zap/session", headers=self.headers).status_code, 409
            )
        with sqlite3.connect(self.store.path("A")) as db:
            db.execute("UPDATE chunks SET data=zeroblob(length(data))")
        with self.client() as c:
            self.assertEqual(
                c.get("/v1/zap/session", headers=self.headers).status_code, 409
            )

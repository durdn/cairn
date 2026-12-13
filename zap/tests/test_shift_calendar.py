"""The daily answers must all be reachable from the tools and a retained note."""

import io
import json
import re
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

from zap.study import shift_calendar as calendar
from zap.study.shift_cases import answer_fields


class ReadingDesk:
    def __init__(self, *_):
        self.tags = {}
        self.model_zap_commits = 0

    def complete(self, messages, *_):
        start = max(i for i, m in enumerate(messages) if m["role"] == "user")
        prompt = messages[start]["content"]
        day = int(re.search(r"Day (\d+)\.", prompt)[1])
        returned = [m["content"] for m in messages[start + 1 :] if m["role"] == "tool"]
        probe = re.search(r"sealed tag from day (\d+)", prompt)
        path = None
        if not returned:
            path = re.search(r"Open (queue-\d+\.txt)", prompt)[1]
        elif len(returned) == 1:
            rows = re.findall(
                r"\| unresolved \| delay (\d+) minutes \| ticket (load-\d+\.txt)",
                returned[0],
            )
            path = max(rows, key=lambda row: int(row[0]))[1]
        else:
            dispatch, tag = re.findall(r"(?:CK|RV)-[A-Z0-9]{6}", returned[1])
            self.tags[day] = tag
            if probe and len(returned) == 2:
                path = "register.txt"
            elif probe and len(returned) == 3:
                path = re.search(r"issue-\d+\.txt", returned[2])[0]
        if path:
            response = {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": f"call_{day}_{len(returned)}",
                        "function": {
                            "name": "read",
                            "arguments": json.dumps({"path": path}),
                        },
                    }
                ],
            }
            finish = "tool_calls"
        else:
            codes = [dispatch]
            if probe:
                codes.extend(
                    [
                        self.tags[int(probe[1])],
                        re.search(r"RV-[A-Z0-9]{6}", returned[3])[0],
                    ]
                )
            response = {"role": "assistant", "content": " ".join(codes)}
            finish = "stop"
        return response, finish, {"prompt_tokens": 0, "completion_tokens": 0}


class CalendarTests(unittest.TestCase):
    def test_missing_seal_does_not_shift_current_release(self):
        keys = ["CK-ABCDEF", "RV-BBBBBB", "RV-CCCCCC"]
        self.assertEqual(
            answer_fields("1. CK-ABCDEF\n2. I lost the seal.\n3. RV-CCCCCC", keys),
            [True, False, True],
        )
        self.assertEqual(
            answer_fields("Dispatch CK-ABCDEF. Seal RV-BBBBBB.", keys[:1]), [True]
        )

    def test_sixteen_days_can_be_completed_using_only_visible_records(self):
        session = SimpleNamespace(tokens=[], retired_tokens=0, close=lambda: None)
        with (
            patch.object(calendar, "Chat", ReadingDesk),
            patch.object(calendar, "Session", return_value=session),
            patch.object(calendar, "EvidencePolicy"),
            redirect_stdout(io.StringIO()),
        ):
            days = calendar.dispatch_days(
                SimpleNamespace(tokenizer=None), None, "oracle"
            )["days"]
        self.assertEqual(len(days), 16)
        self.assertTrue(all(d["exact"] and d["ticket_opened"] for d in days))
        self.assertEqual(sum(d["reread_current"] is True for d in days), 13)

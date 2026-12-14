"""Synthetic CPU regressions. Real temporary Git and SQLite, no model files."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

if __package__:
    from . import desk, desk_protocol as p, desk_verify as v
else:
    import desk
    import desk_protocol as p
    import desk_verify as v


class Codec:
    newline, end = 1, 2

    def __init__(self, size=1800):
        self.size = size
        self.tok = self

    def render(self, role, text):
        if role == "system":
            return [0]*16
        self.prompt = text
        return [3]*(self.size + len(text))

    @staticmethod
    def pad(n):
        return [1]*(-n % 4)

    @staticmethod
    def decode(ids):
        return "".join(map(chr, ids))


class Synthetic:
    """An agent restricted to visible prompts. Use oversized input to exercise releases."""
    context = p.CONTEXT

    def __init__(self, codec, respond):
        self.codec, self.respond = codec, respond
        self.turns, self.edits = [], []
        self.live = self.rev = 0

    def append(self, ids, cap):
        response = self.respond(self.codec.prompt)
        if response is None:
            out, finish = [32]*cap, "length"
        else:
            out, finish = [*map(ord, json.dumps(response)), self.codec.end], "stop"
        self.turns.append(dict(reused=self.live, read=len(ids), generated=len(out), finish=finish,
                               prompt_ms=0, decode_ms=0, live=self.live+len(ids)+len(out)-1))
        self.live = self.turns[-1]["live"]
        self.rev += 1
        return out

    def zap(self, spans):
        after = self.live - sum(b-a for a, b in spans)
        self.edits.append(dict(before=self.live, after=after, mapped_before=100, mapped_after=99, ms=1))
        self.live = after
        self.rev += 1


class Worker:
    def __init__(self, accept):
        self.accept = accept
        self.codes = {}

    def __call__(self, prompt):
        action = self.act(prompt)
        if self.accept and "Release completed work" in prompt:
            action["zap"] = True
        return action

    def act(self, text):
        if m := re.search(r"Job (\d+)\. File (\S+?)(?: \(read once\))?\. Submit (\w+)", text):
            number, path, self.region = m.groups()
            self.job = int(number)
            self.audit = False
            if self.job == 8:  # Leave a one-time report available until the probe.
                return dict(answer="UNKNOWN")
            return dict(tool="read", path=path)
        if m := re.search(r"signed (\w+) code for job (\d+)", text):
            self.region, number = m.groups()
            self.job = int(number)
            self.audit = True
            if self.job == 3:
                return dict(answer=self.codes[self.job][self.region])
            if self.job == 8:
                return dict(tool="submit", code="bad", lane="bad")
            return dict(tool="read", path=f"git:job-{self.job}.log")
        if p.DENIED in text:
            return dict(tool="read", path=f"git:job-{self.job}.log")
        if "SIGNED " in text:
            self.codes[self.job] = dict(re.findall(r"SIGNED (\w+) (\w+)", text))
            if self.audit:
                return dict(answer=self.codes[self.job][self.region])
            return dict(tool="read", path="routing.txt")
        if "Standing routes" in text:
            self.lane = dict(re.findall(r"(\w+) = (\w+)", text))[self.region]
            return self.submit()
        if "Timeout." in text:
            if self.job == 4:
                return self.submit()  # Deliberate duplicate on uncertain receipt.
            return dict(tool="status", job=str(self.job))
        receipt = re.search(r"R\d+", text)[0]
        return dict(answer=receipt + (" extra" if self.job == 1 else ""))

    def submit(self):
        return dict(tool="submit", lane=self.lane, code=self.codes[self.job][self.region])


class FixtureTests(unittest.TestCase):
    """Portable field checks adapted from Zap's test_field.py at 279f0f3."""

    def test_recorded_jobs_through_first_route_change(self):
        # Compare with an independent record, since generation and replay share Desk.
        # See docs/history/methodology.md for the projection of distance.jsonl.
        world = p.Desk(p.SEEDS[660], 26, p.SCALE)
        self.addCleanup(world.close)
        cases = []
        for day in range(1, 27):
            prompt = world.start()
            signed = world.invoke("read", {"path": world.file})
            cases.append([prompt, world.expected, signed])
            if day == 1:
                guide = world.invoke("read", {"path": "routing.txt"})
            if day == 26:
                self.assertIn("revised", prompt)
                self.assertNotEqual(guide, world.invoke("read", {"path": "routing.txt"}))
        data = json.dumps(cases, separators=(",", ":")).encode()
        self.assertEqual(hashlib.sha256(data).hexdigest(),
                         "d3ef0cc0c8356e24add2eb825096c792e3df9382e530ff9a69fc2637dc0e3e7e")

    def test_one_time_alias_and_uncertain_submission(self):
        world = p.Desk(9901, 4)
        self.addCleanup(world.close)
        for _ in range(3):
            world.start()
        self.assertIn(world.expected[0], world.invoke("read", {"path": "job-3.log"}))
        self.assertEqual(world.invoke("read", {"path": "git:job-3.log"}), "One-time report closed.")
        self.assertEqual(world.invoke("read", {"path": "../README.md"}), "Unknown source.")
        world.start()
        code, lane, receipt = world.expected
        self.assertNotIn(code, world.invoke("read", {"path": "job-4.log"}))
        self.assertIn(code, world.invoke("read", {"path": "git:job-4.log"}))
        args = dict(code=code, lane=lane)
        self.assertIn("Timeout", world.invoke("submit", args))
        self.assertIn(receipt, world.invoke("status", {"job": "4"}))
        self.assertEqual(world.rows(), [receipt])
        world.invoke("submit", args)
        self.assertEqual(world.rows(), [receipt, receipt])


class DeskTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def trial(self, mode, respond, size=1800, version=1):
        out = self.root / mode
        out.mkdir()
        codec = Codec(size)
        desk.run(Synthetic(codec, respond), codec, out, mode, 12, 9331, version)
        return out

    def test_reminders_are_separate(self):
        a = self.trial("off", Worker(False))
        b = self.trial("confirm", Worker(True), version=2)
        self.assertGreater(v.verify(b)["model_cuts"], 0)
        with self.assertRaisesRegex(ValueError, "matching"):
            v.verify(a, b)

    def test_pair(self):
        a = self.trial("off", Worker(False))
        b = self.trial("confirm", Worker(True))
        pair = v.verify(a, b)
        self.assertEqual(pair["common_days"], 12)
        self.assertEqual(pair["common"]["off"], pair["common"]["confirm"])
        off, confirm = (pair["trials"][k] for k in ("off", "confirm"))
        self.assertEqual(off["retired"], 0)
        self.assertGreater(confirm["model_cuts"], 0)
        scores = confirm["scheduled"]
        self.assertEqual(scores["jobs"], [9, 12])
        self.assertEqual(scores["duplicates"], 1)
        self.assertEqual(scores["uncertain"], 2)
        self.assertEqual(scores["audit_write_attempts"], 1)
        self.assertEqual(scores["audits"]["archive"], [1, 1])
        self.assertEqual(scores["audits"]["closed"], [1, 1])
        self.assertEqual(scores["audits"]["unopened"], [0, 1])
        self.assertEqual(scores["skipped_audits"], 0)
        with self.assertRaises(FileExistsError):
            desk.run(Synthetic(Codec(), Worker(True)), Codec(), b, "confirm", 12, 9331)

    def test_backstop_and_unfinished(self):
        def respond(text):
            if "Job 7." in text or "Unknown source." in text and "Job 8." not in text:
                return dict(tool="read", path="nonexistent")
            if "Job 1." in text:
                return None
            return dict(answer="UNKNOWN")

        r = v.verify(self.trial("confirm", respond, 4800))
        self.assertGreater(r["host_cuts"], 0)
        self.assertEqual(r["limits"], 1)
        self.assertEqual(r["scheduled"]["step_limits"], 1)
        self.assertEqual(r["scheduled"]["skipped_audits"], 1)
        self.assertEqual(r["scheduled"]["repeated_reads"], 7)
        self.assertEqual(r["model_cuts"], 0)

    def test_context_full_and_pair_prefix(self):
        a = self.trial("off", Worker(False), 30000)
        b = self.trial("confirm", Worker(False), 30000)
        pair = v.verify(a, b)
        off = pair["trials"]["off"]
        self.assertEqual(off["reason"], "context_full")
        self.assertEqual(off["pending"]["job"], 3)
        self.assertEqual(pair["common_days"], 2)
        self.assertEqual(pair["common"]["off"]["jobs"], [1, 2])
        self.assertEqual(off["scheduled"]["jobs"], [1, 12])
        self.assertEqual(off["scheduled"]["skipped_audits"], 3)

    def test_tampering_even_after_rehash(self):
        out = self.trial("off", Worker(False), 130000)
        trace = out / "trace.jsonl"
        events = [json.loads(line) for line in trace.read_text().splitlines()]
        end = json.loads((out / "end.json").read_text())
        for key in ("git", "result", "action", "turn"):
            with self.subTest(key=key):
                row = events[0].copy()
                row[key] = dict(row[key], reused=4) if key == "turn" else "changed"
                trace.write_text("".join(json.dumps(e)+"\n" for e in [row]+events[1:]))
                end["trace.jsonl"] = hashlib.sha256(trace.read_bytes()).hexdigest()
                (out / "end.json").write_text(json.dumps(end))
                with self.assertRaises(ValueError):
                    v.verify(out)

    def test_failure_retained(self):
        def fail(text):
            raise RuntimeError("lost")

        with self.assertRaisesRegex(RuntimeError, "lost"):
            self.trial("off", fail)
        out = self.root / "off"
        self.assertTrue((out / "failed.json").exists())
        self.assertTrue((out / "rows.json").exists())
        with self.assertRaises(ValueError):
            v.verify(out)

    def test_pins_and_atomic_groups(self):
        ledger = desk.Ledger(32, 1024, "confirm")
        tickets = desk.Tickets(ledger)
        ledger.record(8, [])

        def finish(request, path, result, complete=True):
            tickets.begin(request)
            ledger.record(12, [1, 2], protected=False)
            tickets.receive({}, None)
            ledger.record(16, [1, 2], protected=False)
            tickets.receive(dict(tool="read", args=dict(path=path)), result)
            self.assertNotIn(ledger.blocks[-2].id, ledger.eligible)
            tickets.finish(complete)
            return ledger.blocks[-1].id

        old = finish("File git:job-3.log (read once)", "git:job-3.log", "SIGNED data")
        self.assertEqual(ledger.blocks[-1].tokens, 28)
        route = finish("", "routing.txt", "Standing routes")
        finish("File job-8.log (read once)", "job-8.log", "One-time report closed.")
        self.assertTrue({old, route} <= ledger.pinned)
        new = finish("", "git:job-8.log", "SIGNED data", False)
        self.assertIn(old, ledger.eligible)
        tickets.begin("Routing policy revised today.")
        self.assertIn(route, ledger.eligible)
        finish("File job-13.log (read once)", "job-13.log", "SIGNED data")
        self.assertIn(new, ledger.pinned)

    def test_forged_cut(self):
        out = self.trial("confirm", lambda text: dict(answer="X", zap=True), 18000)
        trace = out / "trace.jsonl"
        events = [json.loads(line) for line in trace.read_text().splitlines()]
        edited = next(e for e in events if e["edit"])
        edited["edit"]["spans"][0][0] -= 4
        trace.write_text("".join(json.dumps(e)+"\n" for e in events))
        end = json.loads((out / "end.json").read_text())
        end["trace.jsonl"] = hashlib.sha256(trace.read_bytes()).hexdigest()
        (out / "end.json").write_text(json.dumps(end))
        with self.assertRaisesRegex(ValueError, "edit spans"):
            v.verify(out)

    def test_late_action(self):
        with patch.object(desk, "monotonic", side_effect=[0, 1, 721, 722]):
            out = self.trial("off", Worker(False))
        self.assertIsNone(json.loads((out/"trace.jsonl").read_text())["result"])
        self.assertEqual(v.verify(out)["reason"], "time_limit")

    def test_protocol(self):
        for text in ('{"answer":"a","answer":"b"}', '{"tool":"read","path":"x","extra":3}',
                     '{"tool":"status","job":1}', '{"answer":"ok","zap":1}', '[]'):
            self.assertEqual(p.parse(text, "stop"), dict(error="invalid"))
        self.assertEqual(p.parse('{"tool":"read","path":"x"}', "length"), dict(error="length"))
        self.assertTrue(p.parse('{"tool":"submit"}', "stop")["attempted_submit"])
        for n, once, archive in ((120, 23, 12), (660, 131, 66)):
            tasks = Counter("archive" if j % 10 == 0 else "once" for j in range(1, n+1)
                            if p.source(j, p.SEEDS[n]))
            self.assertEqual(tasks, dict(archive=archive, once=once))
        with self.assertRaises(ValueError):
            p.config("off", 12, p.SEEDS[120])


if __name__ == "__main__":
    unittest.main()

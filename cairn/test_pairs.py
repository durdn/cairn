"""Synthetic receipts only. No zebench, Pi, GPU, session directories or sockets required."""
import io
import json
from pathlib import Path
import tempfile
import tomllib
import unittest
from unittest.mock import patch

import pairs as p
import pairs_report as report
import pairs_verify as v
from progress import snapshot
from stalls import tool_stalls


TASKS = [dict(id=f"{tier}-{i}", tier=tier, track="agentic")
         for tier, count in zip("SMH", (8, 10, 9)) for i in range(count)]
SM = v.digest(t["id"] for t in TASKS[:18])
SMH = v.digest(t["id"] for t in TASKS)


def jsonl(path, events):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")


def trace(mode):
    start = dict(event="start", mode=mode, engine_sha256="hash", context=v.CONTEXT, target=v.TARGET,
                 pid=123, worker_pid=456)
    turn = dict(event="turn", rev=1, read=40000, generated=5, reused=0, live=40004, repeat_reads=1,
                write=True, prompt_ms=12, decode_ms=5, finish="stop", seconds=4)
    events = [start, dict(event="pressure", projected=40000), turn, dict(event="retry", rev=1)]
    if mode == "confirm":
        events += [dict(event="decision", accepted=True),
                   dict(event="edit", rev=2, source="model", before=40004, after=4, ms=2)]
    live = events[-1].get("after", turn["live"])
    return events + [dict(turn, read=4, write=False, rev=events[-1]["rev"]+1, reused=live, live=live+8),
                     dict(event="close", reason="normal")]


def artifact(root, task, arm, passed=True, timeout=False):
    tid = task["id"]
    model, mode = v.ARMS[arm]
    profile = dict(model=model, effort="off", harness="pi")
    rec = dict(profile, elapsed_s=600.2 if timeout else 12, returncode=124 if timeout else 0,
               timed_out=timeout, stderr="")
    original = dict(task_id=tid, tier=task["tier"], track="agentic", elapsed_s=rec["elapsed_s"],
                    passed=passed, returncode=int(not passed), timed_out=False)
    meta = dict(profile, task_count=1, task_set_sha256=v.digest([tid]), adapter="aw", bounded_mode="agentic_only")
    run = root / "run"
    artifacts = run / "artifacts"
    artifacts.mkdir(parents=True)
    p.save(artifacts / (tid + ".json"), rec)
    (artifacts / (tid + ".patch")).write_text("abc\n", encoding="utf-8")
    p.save(run / "regrade.json", dict(meta, results=[original], regrade_diffs=[]))
    p.save(run / "run.json", dict(meta, results=[dict(original, agent_timed_out=timeout, timed_out=timeout,
                                                    agent_rc=rec["returncode"], grade_timed_out=False, patch_bytes=4)]))
    events = trace(mode)
    jsonl(root / "worker/trace.jsonl", events[:-1] if timeout else events)
    p.save(root / "cleanup.json", dict(pid=123, worker_pid=456, exited=True, lease_free=True))
    msg = dict(role="assistant", provider="cairn", model=model.split("/")[1], thinkingLevel="off")
    jsonl(root / "pi/sessions/a/session.jsonl", [
        dict(type="session", timestamp="2026-01-01T00:00:00Z"),
        dict(type="message", message=dict(msg, stopReason="toolUse", usage=dict(input=40000, cacheRead=0, output=5))),
        dict(type="message", timestamp="2026-01-01T00:00:05Z",
             message=dict(role="toolResult", toolName="edit", isError=False)),
        dict(type="message", message=dict(msg, stopReason="stop",
             usage=dict(input=4, cacheRead=4 if arm == "B" else 40004, output=5)))])


class Study(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        for mock in (patch.object(p, "SM", SM), patch.object(p, "SMH", SMH),
                     patch.object(p, "fingerprint", return_value={"engine": "hash"}),
                     patch.object(p, "attempt", self.fake), patch("sys.stderr", new_callable=io.StringIO)):
            mock.start()
            self.addCleanup(mock.stop)
        self.tasks = p.schedule(TASKS[::-1])
        self.cap = {"A": 3, "B": 4}
        self.calls = []
        history = dict(peak_input={t["id"]: [65536, 65537, 131073][i % 3] for i, t in enumerate(TASKS)},
                       profiles={}, skipped=[])
        (self.root / "pairs").mkdir()
        p.save(self.root / "plan.json", dict(schedule=self.tasks, history=history,
                                              settings=p.SETTINGS, revisions={"engine": "hash"}))
        p.save(self.root / "plan.sha256", v.sha((self.root / "plan.json").read_bytes()))

    def fake(self, root, task, arm, engine, effort):
        self.assertEqual(effort, "off")
        self.calls.append((task["id"], arm))
        passed = int(task["id"][-1]) < self.cap[arm]
        artifact(root, task, arm, passed, task["id"].endswith("-0"))
        return v.verify_attempt(root, task, arm, engine)

    def test_schedule_and_controls(self):
        self.assertEqual([r["id"] for r in self.tasks], [t["id"] for t in TASKS])
        self.assertEqual(p.schedule(TASKS, True)[0]["order"], "BA")
        for wrong in (TASKS[:-1], TASKS[:-1]+TASKS[:1], TASKS+[dict(id="f", tier="F", track="agentic")]):
            with self.assertRaises(ValueError):
                p.schedule(wrong)
        rows = [dict(task_id=t["id"], tier=t["tier"], track="agentic", control=control, valid=True,
                     passed=control == "reference", timed_out=False, returncode=int(control == "parent"))
                for t in TASKS for control in ("parent", "reference")]
        controls = dict(all_valid=True, valid_count=54, total_checks=54, rows=rows)
        p.controls_ok(controls, self.tasks)
        rows[0] = rows[1]
        with self.assertRaises(ValueError):
            p.controls_ok(controls, self.tasks)

    def test_resume_pins_only_reviewed_verifier_and_checkout(self):
        path = self.root / "plan.json"
        plan = v.read(path)
        plan["revisions"].update(zap="1" * 40, files={"worker.py": "a" * 64, "pairs.py": "b" * 64})
        path.write_text(json.dumps(plan))
        pin = v.sha(path.read_bytes())
        (self.root / "plan.sha256").write_text(json.dumps(pin))
        review = dict(plan=pin, reason="review", resume_zap="2" * 40, files={"pairs.py": "c" * 64})
        amendment = self.root / "verification.json"
        p.save(amendment, review)
        rev = dict(engine="hash", zap=review["resume_zap"], files={"worker.py": "a" * 64, **review["files"]})
        with patch.object(p, "fingerprint", return_value=rev):
            report = p.study(self.root, check_runtime=True)
            self.assertEqual(report["revisions"], plan["revisions"])
            self.assertEqual(report["expected_runtime"], rev)
            rev["zap"] = "3" * 40
            with self.assertRaises(ValueError):
                p.study(self.root, 1)
        self.assertEqual(self.calls, [])
        for change in (dict(plan="wrong"), dict(files={"worker.py": "e" * 64}), dict(resume_zap="HEAD")):
            amendment.write_text(json.dumps({**review, **change}))
            with self.assertRaises(ValueError):
                p.study(self.root)

    def test_confirmed_candidate_hang(self):
        task = self.tasks[0]
        root = self.root / "pairs" / task["id"] / "A"
        artifact(root, task, "A", passed=False, timeout=True)
        for kind in ("run", "regrade"):
            path = root / "run" / (kind + ".json")
            data = v.read(path)
            data["results"][0].update(returncode=124, timed_out=True, grade_timed_out=True)
            path.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            p.study(self.root, 1)
        (root / "probe.log").write_bytes(b"reproduced")
        proof = dict(probe=v.sha(b"reproduced"), task=task["id"], patch=v.sha(b"abc\n"), cause="hang")
        p.save(root / "candidate-hang.json", proof)
        result = p.study(self.root, 1)
        self.assertEqual(self.calls, [(task["id"], "B")])
        a = result["attempts"][task["id"]]["A"]
        self.assertTrue(a["grade_timeout"])
        self.assertFalse(a["passed"])
        (root / "probe.log").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            p.study(self.root)

    def test_resume_and_recompute(self):
        r = p.study(self.root, 2)
        self.assertEqual((r["completed"], r["next"]), (2, "S-2"))
        self.assertEqual(self.calls, [("S-0", "A"), ("S-0", "B"), ("S-1", "B"), ("S-1", "A")])
        r = p.study(self.root, 27)
        self.assertEqual((len(self.calls), r["digest"], r["status"]), (54, SMH, "complete"))
        self.assertEqual(r["groups"]["all"]["patches"]["wins"], ["S-3", "M-3", "H-3"])
        self.assertEqual(r["groups"]["all"]["A"]["passes_at_timeout"], 3)
        self.assertEqual(r["groups"]["long"]["patches"]["n"], 18)
        self.assertEqual(r["groups"]["short"]["patches"]["n"], 9)
        self.assertEqual(r["groups"]["all"]["matched_medians"]["retired"]["delta"], 40000)
        self.assertEqual(r, p.study(self.root))
        self.assertIn("B wins", report.markdown(r))
        (self.root / "pairs/S-0/A/run/artifacts/S-0.patch").write_bytes(b"xyz\n")
        with self.assertRaisesRegex(ValueError, "changed evidence"):
            p.study(self.root)

    def test_gate_requires_both(self):
        self.cap["B"] = 2
        r = p.study(self.root, 27)
        self.assertEqual((r["completed"], r["digest"], r["next"]), (18, SM, None))
        self.assertEqual(r["medium"], {"A": 3, "B": 2})
        self.assertEqual(len(r["extreme"]), 6)
        self.assertEqual(r, p.study(self.root, 1))
        self.assertEqual(len(self.calls), 36)

    def test_never_resume_a_half_pair_or_skip(self):
        (self.root / "pairs/S-2").mkdir()
        with self.assertRaisesRegex(ValueError, "non-contiguous"):
            p.study(self.root, 1)
        (self.root / "pairs/S-0/A").mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            p.study(self.root, 1)
        self.assertFalse(self.calls)

    def test_pause_between_pairs(self):
        p.study(self.root, 1)
        (self.root / "pause-after-pair").touch()
        r = p.study(self.root, 3)
        self.assertEqual((r["completed"], r["next"]), (1, "S-1"))
        self.assertEqual(len(self.calls), 2)

    def test_snapshot_rechecks_seals_and_leaves_partial_pair_unscored(self):
        p.study(self.root, 1)
        self.assertEqual(snapshot(self.root)["next_if_idle"], "S-1")
        root = self.root / "pairs/S-1/B"
        path = root / "worker/trace.jsonl"
        jsonl(path, trace("confirm")[:-1])
        with path.open("ab") as stream:
            stream.write(b'{"event":')
        session = root / "pi/sessions/live.jsonl"
        jsonl(session, [dict(message=dict(role="assistant", content=[
            dict(type="toolCall", id="1", name="bash", arguments={"command": "private text"})]))])
        result = snapshot(self.root)
        self.assertEqual(result["verified"], 1)
        self.assertEqual(result["scores"]["B"]["passes"], 1)
        arm = result["unscored"]["arms"]["B"]
        self.assertEqual((arm["public_turns"], arm["retired"], arm["model_cuts"]), (2, 40000, 1))
        self.assertNotIn("private text", json.dumps(result))
        self.assertEqual(len(self.calls), 2)
        self.assertFalse((root.parent / "verified.json").exists())
        with self.assertRaisesRegex(ValueError, "incomplete"):
            p.study(self.root)
        (self.root / "pairs/S-0/A/run/artifacts/S-0.patch").write_bytes(b"xyz\n")
        with self.assertRaisesRegex(ValueError, "changed evidence"):
            snapshot(self.root)

    def test_isolation_and_command(self):
        a = self.root / "a"
        def fake_run(command, **kwargs):
            self.assertEqual(kwargs["creationflags"], p.NO_WINDOW)
            env = kwargs["env"]
            if "run" in command:
                self.assertEqual(command[4:-1], ["run", "--adapter", "aw", "--harness", "pi", "--model",
                                                 "cairn/qwen4-off", "--effort", "off", "--track", "agentic",
                                                 "--task", "S-0", "--jobs", "1", "--timeout", "600", "--output"])
                self.assertEqual(env["CAIRN_ARM"], "off")
                self.assertEqual(list(Path(env["CAIRN_OUT"]).iterdir()), [])
                self.assertEqual(Path(env["PI_CODING_AGENT_DIR"]), a / "pi")
                artifact(a, TASKS[0], "A", timeout=True)
            else:
                self.assertEqual(command[4:], ["grade", "--run-dir", str(a / "run")])
        with patch.object(p.subprocess, "run", side_effect=fake_run) as mock, patch.object(p, "cleanup") as cleanup:
            row = real_attempt(a, TASKS[0], "A", "hash")
        cleanup.assert_called_once_with(a)
        self.assertEqual(mock.call_count, 2)
        self.assertEqual((row["reason"], row["first_patch_s"], row["closed"]), ("timeout", 5, False))
        b = p.prepare(self.root / "b", "B")
        self.assertEqual(b["CAIRN_ARM"], "confirm")
        self.assertNotEqual(b["CAIRN_OUT"], str(a / "worker"))
        self.assertIn((p.HERE / "pi-cairn.ts").as_posix(), (a / "pi/extensions/cairn.ts").read_text())
        self.assertFalse(v.read(a / "pi/settings.json")["compaction"]["enabled"])
        with self.assertRaises(FileExistsError):
            p.prepare(a, "A")

    def test_isolated_aw_routes(self):
        for arm, (model, _) in v.ARMS.items():
            env = p.prepare(self.root / arm, arm)
            settings = tomllib.loads((Path(env["ALLWHEN_HOME"]) / "config.toml").read_text())["aw"]
            self.assertEqual(settings["one_off_timeout_ms"], 600000)
            for key in ("low", "strong"):
                self.assertEqual(settings["routes"][key], dict(harness="pi", model=model, effort="off"))

    def test_low_routes_and_receipts(self):
        env = p.prepare(self.root / "B", "B", "low")
        self.assertEqual(env["CAIRN_EFFORT"], "low")
        settings = tomllib.loads((Path(env["ALLWHEN_HOME"]) / "config.toml").read_text())["aw"]
        self.assertEqual(settings["routes"]["low"]["effort"], "low")
        self.assertEqual(v.read(self.root / "B/pi/settings.json")["defaultThinkingLevel"], "low")
        with self.assertRaisesRegex(ValueError, "effort"):
            v.trace_stats(trace("off"), "off", "hash", False, "low")
        edit = dict(groups=[["b1", 8, False], ["b2", 16, True], ["b3", 8, False], ["b4", 12, True],
                            ["b5", 8, False]], pending=2, before=50, after=22, source="model",
                    spans=[[8, 24], [32, 44]], mapped_before=16, mapped_after=8)
        self.assertEqual(v.check_ranges(edit, "b4"), 22)
        for fault in (dict(spans=[[8, 36]]), dict(pending=0), dict(after=26), dict(mapped_after=17)):
            with self.assertRaises(ValueError):
                v.check_ranges(dict(edit, **fault), "b4")
        with self.assertRaises(ValueError):
            v.check_ranges(edit, "b2")

    def test_repeated_observations(self):
        entries = []
        for i in range(6):
            call = dict(type="toolCall", name="bash", id=str(i), arguments=dict(command=str(i % 2)))
            entries.append(dict(message=dict(role="assistant", content=[call])))
            entries.append(dict(message=dict(role="toolResult", toolCallId=str(i), content=["same"])))
        first = tool_stalls(entries, [])
        self.assertEqual(first["repeated_shell_results"], 4)
        self.assertEqual(first["longest_cycle_calls"], 6)
        self.assertEqual(first["first_cycle_turn"], 1)
        entries[-1]["message"]["content"] = ["changed"]
        self.assertIsNone(tool_stalls(entries, [])["first_cycle_turn"])
        self.assertIsNone(tool_stalls(entries[:-1], [])["first_cycle_turn"])

    def test_cleanup_blocks_if_worker_survives(self):
        jsonl(self.root / "worker/trace.jsonl", trace("off")[:-1])
        with patch.object(p, "exited", side_effect=[True, False]) as check, \
                patch.object(p.socket, "socket"), patch.object(p.socket, "SO_EXCLUSIVEADDRUSE", 4, create=True):
            with self.assertRaisesRegex(ValueError, "worker/engine"):
                p.cleanup(self.root)
        self.assertEqual([c.args[0] for c in check.call_args_list], [123, 456])
        self.assertFalse(v.read(self.root / "cleanup.json")["exited"])

    def test_artifact_mismatch(self):
        for index, (file, change) in enumerate([
            ("run/run.json", lambda d: d.update(model="wrong")),
            ("run/regrade.json", lambda d: d.update(regrade_diffs=[{}])),
            ("run/regrade.json", lambda d: d["results"][0].update(grader_error=True)),
            ("run/regrade.json", lambda d: d["results"][0].update(timed_out=True)),
            ("run/regrade.json", lambda d: d["results"][0].update(returncode=1, passed=False)),
            ("run/run.json", lambda d: d["results"].append(d["results"][0])),
            ("cleanup.json", lambda d: d.update(exited=False)),
            ("cleanup.json", lambda d: d.update(lease_free=False)),
        ]):
            root = self.root / str(index)
            artifact(root, TASKS[0], "A")
            data = v.read(root / file)
            change(data)
            (root / file).write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                v.verify_attempt(root, TASKS[0], "A", "hash")

    def test_gate_receipts(self):
        for mode, cuts in (("off", 0), ("confirm", 1)):
            events = trace(mode)[:-1] + [dict(event="verified", writes=1, retired=40000*cuts, rev=2+cuts)]
            jsonl(self.root / mode / "trace.jsonl", events)
        self.assertEqual(len(v.verify_gate(self.root, "hash")), 2)
        events[-1]["writes"] = 2
        jsonl(self.root / "confirm/trace.jsonl", events)
        with self.assertRaises(ValueError):
            v.verify_gate(self.root, "hash")

    def test_receipt_replay(self):
        for index, field in [(0, dict(mode="off")), (0, dict(engine_sha256="x")), (-2, dict(reused=8)),
                             (-2, dict(rev=2)), (-3, dict(after=5)), (-3, dict(source="unknown"))]:
            events = trace("confirm")
            events[index].update(field)
            with self.assertRaises(ValueError):
                v.trace_stats(events, "confirm", "hash", False)
        with self.assertRaises(ValueError):
            v.trace_stats(trace("off")[:-1], "off", "hash", False)
        events = trace("off")[:-1] + [dict(event="error", reason="context_full"),
                                    dict(event="close", reason="context_full")]
        self.assertTrue(v.trace_stats(events, "off", "hash", False)["context_exhausted"])

    def test_sign(self):
        a = dict.fromkeys(range(8), False)
        b = dict.fromkeys(range(8), True)
        self.assertEqual(report.paired(a, b)["sign_p"], 2/256)
        a[0], b[0] = True, False
        self.assertEqual(report.paired(a, b)["sign_p"], 18/256)
        self.assertEqual(report.paired(a, a)["sign_p"], 1.)
        self.assertEqual(report.paired(a, b)["net"], .75)

    def test_usage_and_output_limit(self):
        root = self.root / "example"
        artifact(root, TASKS[0], "A", passed=False)
        path = root / "run/artifacts/S-0.json"
        path.write_text(json.dumps(dict(v.read(path), stderr="native output exceeds its byte bound")))
        row = v.verify_attempt(root, TASKS[0], "A", "hash")
        self.assertEqual(row["reason"], "aw_output_limit")
        session = root / "pi/sessions/a/session.jsonl"
        events = list(v.lines(session))
        events[-1]["message"]["usage"]["cacheRead"] = 0
        jsonl(session, events)
        with self.assertRaisesRegex(ValueError, "usage"):
            v.verify_attempt(root, TASKS[0], "A", "hash")

    def test_historical_cohort(self):
        scores = self.root / "scores.json"
        old = {t["id"]: dict(tier=t["tier"], peak_input=1000, passed=True, seconds=10, agent_timeout=False,
                              sol_passed=False, sol_seconds=600, sol_timeout=True) for t in TASKS}
        p.save(scores, dict(task_set_sha256=SMH, tasks=old))
        rows = [dict(task_id=t["id"], track="agentic", tier=t["tier"], grade_timed_out=False,
                     agent_timed_out=False, passed=True, returncode=0, elapsed_s=10) for t in TASKS]
        rows.extend(dict(track="bounded", task_id=f"x{i}") for i in range(17))
        hosted = dict(model="example", effort="low", harness="codex", adapter="aw", bounded_mode="agentic_aw",
                      task_count=44, task_set_sha256="e764d171846c", results=rows)
        for sample in ("valid", "bad"):
            folder = self.root / ("core-" + sample)
            folder.mkdir()
            rows[0]["grade_timed_out"] = sample == "bad"
            p.save(folder / "run.json", hosted)
        with patch.object(report, "SMH", SMH), patch.object(report, "PI_SHA", v.sha(scores.read_text().encode())), \
                patch.object(report, "digest", side_effect=[SMH, "e764d171846c", "e764d171846c"]):
            history = report.historical(scores, self.root, self.tasks)
        self.assertEqual(history["skipped"], ["core-bad"])
        self.assertEqual(set(history["profiles"]), {report.SOL, report.PI, "codex example low"})


real_attempt = p.attempt

if __name__ == "__main__":
    unittest.main()

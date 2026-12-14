"""Freeze, run and independently verify Cairn Experiment 1. See PAIRS.md."""
import argparse
import ctypes
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import time

from pairs_report import compare, historical, markdown
from pairs_verify import (ARMS, CONTEXT, SM, SMH, TARGET, check_grade, digest, lines, read,
                          require, sha, verify_attempt, verify_gate)


HERE = Path(__file__).resolve().parent
DEV = HERE.parents[1]
ZB, IM = DEV / "zebench", DEV / "imagestream"
ZB_REV = "8f429ff3b3b94f5768218671e48ade5983b59ede"
ENGINE = DEV / "basalt-cairn/bin/basalt.exe"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
BENCH = [sys.executable, "-B", "-m", "zebench"]
PI_SETTINGS = dict(compaction={"enabled": False}, retry={"enabled": False}, defaultThinkingLevel="off",
                   defaultProvider="cairn")
SETTINGS = dict(models={k: list(v) for k, v in ARMS.items()}, pi=PI_SETTINGS, timeout=600, jobs=1,
                seed=42, temperature=0, kv="int8", dflash=0, context=CONTEXT, target=TARGET,
                cut_toward=21845, fallback_above=40960, max_tokens=16384, pack="Qwen4-35B-A3B-NVFP4.basalt")
LOW_SETTINGS = dict(SETTINGS, pi=dict(PI_SETTINGS, defaultThinkingLevel="low"), reasoning_budget=4096)


def save(path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2, allow_nan=False)
        file.write("\n")


def output(cwd, args):
    return subprocess.check_output(args, cwd=cwd, creationflags=NO_WINDOW, encoding="utf-8").strip()


def fingerprint():
    zb = output(ZB, ["git", "rev-parse", "HEAD"])
    require(zb == ZB_REV and not output(ZB, ["git", "status", "--porcelain", "--", "zebench", "suites"]),
            "expected clean pinned zebench runner and suites")
    sources = [HERE / name for name in ("pi-cairn.ts", "worker.py", "bridge.py", "memory.py", "engine.py",
                                        "pairs.py", "pairs_verify.py", "pairs_report.py", "stalls.py", "gate.py")]
    # Other operators may be working in Studio. Pin exactly the handoff scripts
    # and historical comparison we consume, including their on-disk contents.
    inputs = ["ops/local/Start-PiQwen.ps1", "ops/local/Pi-Basalt.ps1", "research/qwen4-agentic.json"]
    sources += [IM / name for name in inputs]
    sources += [DEV / "pi/packages/ai/dist/utils/event-stream.js",
                DEV / "pi/packages/ai/dist/utils/transcript.js"]
    return dict(zebench=zb, zap=output(HERE, ["git", "rev-parse", "HEAD"]),
                imagestream_inputs=output(IM, ["git", "log", "-1", "--format=%H", "--", *inputs]),
                engine=sha(ENGINE.read_bytes()), aw=sha(Path(shutil.which("aw")).read_bytes()),
                files={p.name: sha(p.read_bytes()) for p in sources})


def schedule(tasks, reverse=False):
    tiers = {t["id"]: t["tier"] for t in tasks}
    require(len(tiers) == len(tasks) == 27 and all(t["track"] == "agentic" for t in tasks)
            and digest(tiers) == SMH, "expected 27 unique agentic S/M/H tasks")
    order = []
    for tier, count in zip("SMH", (8, 10, 9)):
        ids = sorted(i for i, t in tiers.items() if t == tier)
        require(len(ids) == count, "unexpected tiers")
        for tid in ids:
            order.append(dict(id=tid, tier=tier, order="BA" if (len(order) + reverse) % 2 else "AB"))
    require(digest(t["id"] for t in order[:18]) == SM, "different S+M digest")
    return order


def controls_ok(controls, tasks):
    expected = {(t["id"], t["tier"], c) for t in tasks for c in ("parent", "reference")}
    require(controls["all_valid"] is True and controls["valid_count"] == controls["total_checks"] == 54,
            "expected all 54 valid controls")
    for row in controls["rows"]:
        check_grade(row)
        key = row["task_id"], row["tier"], row["control"]
        require(key in expected and row["valid"] is True and row["track"] == "agentic"
                and row["passed"] is (row["control"] == "reference") and row["timed_out"] is False,
                "wrong control")
        expected.remove(key)
    require(not expected, "missing controls")


def freeze(root, controls, gate, reverse, effort="off"):
    require(not root.exists() and not root.is_relative_to(DEV), "choose a new run directory outside dev")
    rev = fingerprint()
    require({r["engine"] for r in read(HERE / "results.json")} == {rev["engine"]}, "unexpected engine build")
    listing = output(ZB, BENCH + ["list", "--track", "agentic", "--tier", "S", "--tier", "M", "--tier", "H",
                                  "--json"])
    tasks = schedule(json.loads(listing)["tasks"], reverse)
    controls_ok(read(controls), tasks)
    history = historical(IM / "research/qwen4-agentic.json", ZB / "results", tasks)
    settings = LOW_SETTINGS if effort == "low" else SETTINGS
    plan = dict(frozen=datetime.now(timezone.utc).isoformat(), revisions=rev, settings=settings,
                imagestream_at_freeze=output(IM, ["git", "rev-parse", "HEAD"]),
                controls_sha256=sha(controls.read_bytes()), gate=verify_gate(gate, rev["engine"], effort),
                schedule=tasks, history=history, digests=[SM, SMH])
    root.mkdir(parents=True)
    (root / "pairs").mkdir()
    save(root / "plan.json", plan)
    save(root / "plan.sha256", sha((root / "plan.json").read_bytes()))


def prepare(root, arm, effort="off", *, pilot=None):
    require(effort in ("off", "low"), "unsupported effort")
    if pilot is not None:
        require(arm == "B" and effort == "low" and pilot in ("confirm", "guard", "silent"), "wrong pilot")
    root = root.resolve()
    model, mode = ARMS[arm]
    pi, worker, aw = root / "pi", root / "worker", root / "aw"
    root.mkdir()
    worker.mkdir()
    aw.mkdir()
    # zebench copies this to its ephemeral ALLWHEN_HOME and sets the matching timeout.
    route = f'harness = "pi"\nmodel = "{model}"\neffort = "{effort}"\n'
    (aw / "config.toml").write_text(
        f"[aw]\none_off_timeout_ms = 600000\n[aw.routes.low]\n{route}[aw.routes.strong]\n{route}",
        encoding="utf-8")
    (pi / "extensions").mkdir(parents=True)
    save(pi / "settings.json", dict(PI_SETTINGS, defaultModel=model.split("/")[1], defaultThinkingLevel=effort))
    extension = json.dumps((HERE / "pi-cairn.ts").as_posix())
    (pi / "extensions/cairn.ts").write_text("export { default } from " + extension + ";\n", encoding="utf-8")
    env = dict(os.environ, PI_CODING_AGENT_DIR=str(pi), PI_OFFLINE="1", CAIRN_ARM=mode, CAIRN_OUT=str(worker),
               ALLWHEN_HOME=str(aw), CAIRN_EFFORT=effort, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    env.pop("CAIRN_PILOT", None)
    if pilot is not None:
        env["CAIRN_PILOT"] = pilot
    return env


def exited(pid):
    """Wait for a Windows process without signalling a possibly recycled PID."""
    from ctypes import wintypes as w
    require(type(pid) is int and 0 < pid < 2**32, "invalid PID")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.restype = w.HANDLE
    kernel.OpenProcess.argtypes = [w.DWORD, w.BOOL, w.DWORD]
    handle = kernel.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
    if not handle:
        return ctypes.get_last_error() == 87  # ERROR_INVALID_PARAMETER, no such process
    try:
        return kernel.WaitForSingleObject(w.HANDLE(handle), 15000) == 0
    finally:
        kernel.CloseHandle(w.HANDLE(handle))


def cleanup(root):
    trace = root / "worker/trace.jsonl"
    start = next(lines(trace), {}) if trace.exists() else {}
    pids = [start[k] for k in ("pid", "worker_pid") if k in start]
    done = bool(pids) and all(exited(p) for p in pids)
    free = False
    for _ in range(20):
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            try:
                sock.bind(("127.0.0.1", 8791))
                free = True
                break
            except OSError:
                time.sleep(.25)
    save(root / "cleanup.json", dict(pid=start.get("pid"), worker_pid=start.get("worker_pid"),
                                     exited=done, lease_free=free))
    require(free and done, "inspect worker/engine exit and lease 8791 before proceeding")


def attempt(root, task, arm, engine, effort="off", *, pilot=None):
    env = prepare(root, arm, effort, pilot=pilot)
    run = str(root / "run")
    def invoke(action, *args):
        with (root / (action + ".log")).open("xb") as log:
            subprocess.run(BENCH + [action, *args], cwd=ZB, env=env, creationflags=NO_WINDOW,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
    try:
        invoke("run", "--adapter", "aw", "--harness", "pi", "--model", ARMS[arm][0], "--effort", effort,
               "--track", "agentic", "--task", task["id"], "--jobs", "1", "--timeout", "600", "--output", run)
    finally:
        cleanup(root)
    invoke("grade", "--run-dir", run)
    return verify_attempt(root, task, arm, engine, effort, pilot=pilot)


def medium(pairs):
    return {arm: sum(r[arm]["passed"] for r in pairs.values() if r["tier"] == "M") for arm in "AB"}


def load_plan(root):
    plan_path = root / "plan.json"
    raw = plan_path.read_bytes()
    require(read(root / "plan.sha256") == sha(raw), "plan changed")
    plan = json.loads(raw)
    rev = plan["revisions"].copy()
    amendment = root / "verification.json"
    if amendment.exists():
        review = read(amendment)
        require(review["plan"] == sha(raw) and review["reason"]
                and set(review) <= {"plan", "reason", "files", "resume_zap"}
                and set(review["files"]) <= {"pairs_verify.py", "pairs.py"}
                and all(re.fullmatch("[a-f0-9]{64}", s) for s in review["files"].values()),
                "invalid grading review")
        rev["files"] = {**rev["files"], **review["files"]}
        if "resume_zap" in review:
            require(re.fullmatch("[a-f0-9]{40}", review["resume_zap"]), "invalid resume revision")
            rev["zap"] = review["resume_zap"]
    return plan, rev


def study(root, budget=0, check_runtime=False):
    plan, rev = load_plan(root)
    tasks = plan["schedule"]
    require(plan["settings"] in (SETTINGS, LOW_SETTINGS), "unknown study settings")
    effort = plan["settings"]["pi"]["defaultThinkingLevel"]
    if check_runtime:
        require(fingerprint() == rev, "frozen implementation changed")
    directory = root / "pairs"
    pending = {p.name for p in directory.iterdir()}
    pairs = {}
    status, next_id = "complete", None
    for task in tasks:
        tid = task["id"]
        if task["tier"] == "H" and min(medium(pairs).values()) < 3:
            status = "stopped at medium gate"
            break
        folder = directory / tid
        row = dict(order=task["order"], tier=task["tier"])
        seal = folder / "verified.json"
        if tid in pending and not seal.exists() and budget and (folder / task["order"][0] / "candidate-hang.json").is_file():
            # Finish the interrupted pair only after reproducing the first
            # candidate's hang. Never generate the first arm again.
            first, second = task["order"]
            require(pending == {tid} and {p.name for p in folder.iterdir()} == {first},
                    "unexpected attempts alongside reviewed hang")
            row[first] = verify_attempt(folder / first, task, first, rev["engine"], effort)
            require(row[first].get("grade_timeout") and fingerprint() == rev,
                    "unverified interruption or changed implementation")
            row[second] = attempt(folder / second, task, second, rev["engine"], effort)
            save(seal, row)
            pending.remove(tid)
            budget -= 1
        elif tid in pending:
            pending.remove(tid)
            require(seal.is_file() and {p.name for p in folder.iterdir()} == {"A", "B", seal.name},
                    f"incomplete or unexpected attempt at {tid} after {len(pairs)} pairs, inspect before resume")
            for arm in task["order"]:
                row[arm] = verify_attempt(folder / arm, task, arm, rev["engine"], effort)
            require(row == read(seal), f"changed evidence for {tid}")
        elif budget and not (root / "pause-after-pair").exists():
            require(not pending, "non-contiguous schedule")
            for arm in task["order"]:
                require(fingerprint() == rev, "frozen implementation changed")
                if arm == task["order"][0]:
                    folder.mkdir()  # exclusive task claim, including across simultaneous launches
                print(f"{tid} {arm}", file=sys.stderr, flush=True)
                row[arm] = attempt(folder / arm, task, arm, rev["engine"], effort)
            save(seal, row)
            budget -= 1
        else:
            status, next_id = "paused", tid
            break
        pairs[tid] = row
    require(not pending, "unexpected attempts outside schedule or gate")
    cohort = digest(pairs)
    if status != "paused":
        require(cohort == (SMH if status == "complete" else SM), "incomplete cohort")
    return dict(status=status, completed=len(pairs), digest=cohort, next=next_id, medium=medium(pairs),
                revisions=plan["revisions"], expected_runtime=rev, settings=plan["settings"],
                **compare(pairs, plan["history"]))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    subs = cli.add_subparsers(dest="action", required=True)
    freeze_cmd, run, report = (subs.add_parser(k) for k in ("freeze", "run", "report"))
    for cmd in (freeze_cmd, run, report):
        cmd.add_argument("directory", type=Path)
    freeze_cmd.add_argument("--controls", type=Path, required=True)
    freeze_cmd.add_argument("--gate", type=Path, required=True, help="directory from gate.py")
    freeze_cmd.add_argument("--reverse", action="store_true")
    freeze_cmd.add_argument("--effort", choices=("low", "off"), default="off")
    run.add_argument("--gpu-released", required=True, action="store_true")
    run.add_argument("--pairs", type=int, choices=range(1, 28), default=1)
    report.add_argument("--markdown", action="store_true")
    report.add_argument("--check-runtime", action="store_true", help="also check the runtime before resuming")
    args = cli.parse_args()
    root = args.directory.resolve()
    if args.action == "freeze":
        freeze(root, args.controls, args.gate, args.reverse, args.effort)
    result = study(root, getattr(args, "pairs", 0), getattr(args, "check_runtime", False))
    if args.action != "report":
        result = {k: result[k] for k in ("status", "completed", "next", "medium", "digest")}
    print(markdown(result) if getattr(args, "markdown", False) else json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

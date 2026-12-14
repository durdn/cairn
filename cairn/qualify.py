"""Live cancellation, Pi/aw round trip and deadline checks on a synthetic workspace."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from pairs import (HERE, NO_WINDOW, ARMS, cleanup, lines, prepare, require, save, sha,
                   ENGINE)
from pairs_verify import session_stats, trace_stats


def cancel(folder, effort, pilot=None):
    env = prepare(folder, "B", effort, pilot=pilot)
    command = [sys.executable, "-B", "-u", str(HERE / "worker.py"), "--mode", "confirm"]
    with subprocess.Popen(command, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, encoding="utf-8", creationflags=NO_WINDOW) as child:
        try:
            request = dict(system="Follow instructions.", tools=[], max_tokens=1024, messages=[
                dict(role="user", content="Write the numbers from one through five hundred in English.")])
            if effort == "low":
                request.update(effort=effort, reasoning_budget=4096, max_tokens=16384)
            child.stdin.write(json.dumps(request) + "\n")
            child.stdin.flush()
            first = json.loads(child.stdout.readline())
            require(first["event"] == "text", f"no stream {first}")
            output, _ = child.communicate('{"cancel":true}\n', timeout=30)
            events = [json.loads(line) for line in output.splitlines()]
            require(not any(e["event"] == "done" for e in events) and events[-1]["reason"] == "cancelled",
                    f"unexpected termination after cancel: {events[-1].get('reason', events[-1]['event'])}")
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()
    cleanup(folder)


def smoke(folder, timeout, effort, pilot=None):
    arm = "A" if timeout else "B"
    env = prepare(folder, arm, effort, pilot=pilot)
    model, mode = ARMS[arm]
    if pilot == "silent":
        mode = "silent"
    work = folder / "fixture"
    work.mkdir()
    (work / "source.txt").write_text("The code is AZURE-193.", encoding="utf-8")
    prompt = ("Read source.txt using read. Write just its code to answer.txt via the write tool. "
              "Then reply DONE. Do not use any other tool.")
    if timeout:
        # Keep a real Pi session open past the aw deadline without launching a shell sleep
        # from a model tool. Only this fixture extension blocks the first returned event.
        source = json.dumps((HERE / "pi-cairn.ts").as_posix())
        (folder / "pi/extensions/cairn.ts").write_text(
            "import install from " + source + ";\n"
            "export default function(pi) { install({on: pi.on.bind(pi), registerProvider(id, config) {\n"
            "  pi.registerProvider(id, {...config, streamSimple(model, ctx, options) {\n"
            "    return config.streamSimple(model, ctx, {...options, onProviderStreamEvent: async () => {\n"
            "      await new Promise(resolve => setTimeout(resolve, 650000));\n"
            "    }});\n"
            "  }});\n"
            "}}); }\n", encoding="utf-8")
        prompt = "Reply with OK only."
    start = time.monotonic()
    run = subprocess.run(["aw", "--raw", "--harness", "pi", "--model", model, "--effort", effort, prompt],
                         cwd=work, env=env, capture_output=True, timeout=635, creationflags=NO_WINDOW)
    elapsed = time.monotonic() - start
    (folder / "aw.log").write_bytes(run.stderr)
    cleanup(folder)
    events = list(lines(folder / "worker/trace.jsonl"))
    stats = trace_stats(events, mode, sha(ENGINE.read_bytes()), timeout, effort, pilot=pilot)
    if timeout:
        require(run.returncode and 598 < elapsed < 630 and b"native provider timed out" in run.stderr.lower()
                and stats["turns"] == 1, "aw deadline did not interrupt a real session")
    else:
        require(run.returncode == 0 and (work / "answer.txt").read_text().strip() == "AZURE-193"
                and stats["write_proposals"] == 1 and stats["turns"] >= 3, "synthetic Pi edit failed")
        session, = (folder / "pi/sessions").rglob("*.jsonl")
        public = [e for e in events if e["event"] == "turn" and not e["private"]]
        stats.update(session_stats(session, model, public, False, effort))
        require(stats["compactions"] == 0 and stats["stop"] == "stop", "unexpected Pi compaction or stop")
    save(folder / "verified.json", dict(elapsed=elapsed, **stats))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--effort", choices=("off", "low"), default="off")
    cli.add_argument("--pilot", choices=("guard", "silent"))
    cli.add_argument("checks", choices=("cancel", "smoke", "timeout"), nargs="+")
    args = cli.parse_args()
    if args.pilot and (args.effort != "low" or "timeout" in args.checks):
        cli.error("pilot checks use low effort and support cancel and smoke")
    args.out.mkdir(parents=True, exist_ok=True)
    for check in args.checks:
        folder = args.out.resolve() / check
        if check == "cancel":
            cancel(folder, args.effort, args.pilot)
        else:
            smoke(folder, check == "timeout", args.effort, args.pilot)
        print(check, "verified", flush=True)

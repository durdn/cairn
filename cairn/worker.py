"""Cairn's single-owner local session. Text NDJSON on stdio, no network inference endpoint."""
import argparse
from contextlib import contextmanager, ExitStack
import ctypes
import hashlib
import json
import os
from pathlib import Path
import queue
import socket
import subprocess
import sys
import threading
import time

from bridge import Bridge, POLICY, RESUME
from engine import Engine, Codec, NO_WINDOW, LOW_BUDGET

DEV = Path(__file__).resolve().parents[2]
ROOT = Path(r"C:\opt\local-llm")
RUNTIME = DEV / "basalt-cairn"
BASE = ROOT / "bench/qwen4-basalt-v0.7.1"
PACK = BASE / "Qwen4-35B-A3B-NVFP4.basalt"
CONTEXT, TARGET = 262144, 32768


def guard_children():
    """A forced exit (including aw's Windows timeout) must not leave an orphan engine."""
    if os.name != "nt":
        return
    from ctypes import wintypes as w
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = w.HANDLE
    kernel.GetCurrentProcess.restype = w.HANDLE
    kernel.SetInformationJobObject.argtypes = [w.HANDLE, w.INT, w.LPVOID, w.DWORD]
    kernel.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
    # JOBOBJECT_EXTENDED_LIMIT_INFORMATION, Win64. LimitFlags follows two LARGE_INTEGERs.
    if ctypes.sizeof(w.HANDLE) != 8:
        raise RuntimeError("Cairn requires Win64")
    job = kernel.CreateJobObjectW(None, None)
    limits = (w.DWORD * 36)()
    limits[4] = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if (not job or not kernel.SetInformationJobObject(job, 9, limits, ctypes.sizeof(limits))
            or not kernel.AssignProcessToJobObject(job, kernel.GetCurrentProcess())):
        raise ctypes.WinError(ctypes.get_last_error())
    # Handle stays open for this standalone worker's lifetime. Children do not inherit it.


def headroom():
    class Memory(ctypes.Structure):
        _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
            (key, ctypes.c_uint64) for key in ("total", "free", "commit", "available", "v", "av", "ext")]
    memory = Memory()
    memory.length = ctypes.sizeof(memory)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
        raise ctypes.WinError()
    return memory.available / (1 << 30)


def handoff():
    launcher = DEV / "imagestream/ops/local/Start-PiQwen.ps1"
    result = subprocess.run(["pwsh", "-NoProfile", "-WindowStyle", "Hidden", "-File", str(launcher),
                             "-Root", str(ROOT), "-LeaseHeld", "-PrepareOnly"],
                            capture_output=True, timeout=100, creationflags=NO_WINDOW)
    if result.returncode:
        raise RuntimeError("Local PC handoff failed: " + result.stderr.decode(errors="replace")[-600:])
    if headroom() < 44:
        raise RuntimeError("Need 44 GiB of free Windows commit before loading")


@contextmanager
def local(mode, out, cancelled, trace, *, parity=False, effort="off", pilot=None, engine_class=Engine):
    """The worker alone holds 8791, including handoff, load, generation and shutdown."""
    if not (RUNTIME / "bin/basalt.exe").is_file() or not PACK.is_file():
        raise FileNotFoundError("Missing Cairn binary or pack")
    os.environ["PATH"] = str(ROOT / "runtime/llama.cpp/current") + os.pathsep + os.environ["PATH"]
    codec = Codec(RUNTIME, PACK)
    binary = hashlib.sha256((RUNTIME / "bin/basalt.exe").read_bytes()).hexdigest()
    if cancelled.is_set():
        raise InterruptedError("Cancelled")
    with socket.socket() as lease, ExitStack() as stack:
        lease.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        lease.bind(("127.0.0.1", 8791))
        lease.listen(1)
        handoff()
        if cancelled.is_set():
            raise InterruptedError("Cancelled")
        if parity:
            subprocess.run([str(RUNTIME / "build/test_pages.exe"), "--gpu"], check=True, timeout=30,
                           creationflags=NO_WINDOW, cwd=RUNTIME, stdout=sys.stderr)
        log = stack.enter_context((out / "engine.log").open("xb")) if out else subprocess.DEVNULL
        if out:
            os.environ["USERPROFILE"] = str(out)
        engine = engine_class(RUNTIME, PACK, CONTEXT, log)
        stack.callback(engine.close)
        done = threading.Event()
        cause = []

        def monitor():
            while not done.wait(.25):
                if cancelled.is_set() or headroom() < 6:
                    cause.append("cancelled" if cancelled.is_set() else "Windows commit below 6 GiB")
                    if engine.process.poll() is None:
                        engine.process.kill()
                    return

        watcher = threading.Thread(target=monitor, daemon=True)
        watcher.start()
        try:
            engine.start()
            trace("start", mode=mode, engine_sha256=binary, context=CONTEXT, target=TARGET,
                  effort=effort, reasoning_budget=LOW_BUDGET if effort == "low" else 0,
                  pid=engine.process.pid, worker_pid=os.getpid(), args=engine.args, seed=42,
                  policy=[POLICY, RESUME] if mode == "confirm" else [],
                  **({"pilot": pilot} if pilot else {}))
            yield engine, codec
        except Exception as exc:
            if cause:
                raise InterruptedError(cause[0]) from exc
            raise
        finally:
            done.set()
            watcher.join()
            if cause:
                # TerminateProcess is asynchronous. Wait for the process handle
                # before Engine.close can try sending QUIT on a closed pipe.
                engine.process.wait(timeout=15)


def emit(event, **fields):
    print(json.dumps(dict(event=event, **fields), allow_nan=False), flush=True)


def serve(mode, out, trace):
    requests, cancelled = queue.Queue(), threading.Event()

    def reader():
        try:
            for line in sys.stdin:
                req = json.loads(line)
                if req.get("cancel"):
                    break
                requests.put(req)
        except (ValueError, AttributeError):
            requests.put(ValueError("Invalid request"))
        finally:
            cancelled.set()
            requests.put(None)

    threading.Thread(target=reader, daemon=True).start()
    request = requests.get()
    if isinstance(request, Exception):
        raise request
    if request is None:
        return
    effort = request.get("effort", "off")
    if effort not in ("off", "low") or effort != os.getenv("CAIRN_EFFORT", effort):
        raise ValueError("Unexpected thinking level")
    pilot = os.getenv("CAIRN_PILOT")
    if pilot is not None:
        if (pilot not in ("confirm", "guard", "silent") or mode != "confirm" or effort != "low"
                or not out or os.getenv("CAIRN_ARM") != "confirm"):
            raise ValueError("Invalid benchmark treatment")
        if pilot == "silent":
            mode = "silent"
    with local(mode, out, cancelled, trace, effort=effort, pilot=pilot) as (engine, codec):
        session = Bridge(engine, codec, mode, trace, effort=effort, guard=pilot == "guard")
        while request is not None:
            if isinstance(request, Exception):
                raise request
            result = session.receive(request, lambda chunk: emit("text", text=chunk))
            emit("done", **result)
            while True:
                try:
                    request = requests.get(timeout=1)
                    break
                except queue.Empty:
                    if engine.process.poll() is not None:
                        raise RuntimeError("Engine stopped between turns. Cannot resume session.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("off", "confirm"), required=True)
    parser.add_argument("--desk", choices=(12, 120, 660), type=int)
    parser.add_argument("--out", type=Path, default=os.getenv("CAIRN_OUT"))
    args = parser.parse_args()
    if os.getenv("CAIRN_ARM", args.mode) != args.mode:
        parser.error("Wrong benchmark arm")
    if args.desk and not args.out:
        parser.error("Desk requires --out")
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    guard_children()
    start = time.monotonic()
    with ExitStack() as stack:
        file = None
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
            file = stack.enter_context((args.out / "trace.jsonl").open("x", encoding="utf-8"))

        def trace(event, **fields):
            if file:
                print(json.dumps(dict(event=event, seconds=round(time.monotonic()-start, 4), **fields)),
                      file=file, flush=True)

        reason = "normal"
        try:
            if args.desk:
                import desk
                folder = args.out / "desk"
                folder.mkdir()
                seed = {12: 710413, 120: 197421, 660: 6280197}[args.desk]
                with local(args.mode, args.out, threading.Event(), trace, parity=True) as (engine, codec):
                    desk.run(engine, codec, folder, args.mode, args.desk, seed)
            else:
                serve(args.mode, args.out, trace)
        except Exception as exc:
            reason = "context_full" if isinstance(exc, OverflowError) else str(exc)
            trace("error", reason=reason)
            if args.desk:
                raise
            emit("error", reason=reason)
            return 1
        finally:
            trace("close", reason=reason)


if __name__ == "__main__":
    sys.exit(main())

"""Two actual Inkling generations across a process restart. No DSH profile needed."""
from contextlib import contextmanager
import json
from pathlib import Path
import socket
import subprocess
import tempfile
import time
from urllib.request import Request, build_opener, ProxyHandler
from urllib.error import URLError
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
MODEL = "inkling-2-mini:zap"


@contextmanager
def worker(folder, label, chat):
    run = folder / label
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}/v1/"
    proc = subprocess.Popen([
        "bash", "zap/launch.sh", "--web-sessions", "--run-dir", str(run),
        "--port", str(port), "--checkpoint-dir", str(folder / "sessions"),
        "--memory-head", "zap/study/results/autonomy/memory-head.npz",
        "--desk-adapter", "zap/study/results/focused-desk", "--context-limit", "180224",
    ], cwd=ROOT)
    client = build_opener(ProxyHandler({}))

    def call(path, body=None, key=None):
        token = (run / "capability").read_text().strip()
        headers = {"Authorization": "Bearer " + token, "X-Inkling-Chat": chat,
                   "Content-Type": "application/json"}
        if key:
            headers["Idempotency-Key"] = key
        req = Request(url + path, None if body is None else json.dumps(body).encode(), headers)
        with client.open(req, timeout=300) as response:
            return json.load(response)

    try:
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError("Runner exited during startup")
            try:
                if call("models")["data"][0]["id"] == MODEL:
                    break
            except (FileNotFoundError, URLError):
                time.sleep(0.2)
        else:
            raise TimeoutError("Waiting for runner")
        yield call
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def main():
    if not __debug__:
        raise SystemExit("Run without -O so verification is active.")
    chat = "smoke-" + uuid4().hex
    with tempfile.TemporaryDirectory() as temp:
        with worker(Path(temp), "first", chat) as call:
            request = dict(model=MODEL, instructions="target length: low",
                           input="Remember the code 87341. Reply only with OK.",
                           reasoning={"effort": "none"}, temperature=0, max_output_tokens=128)
            first = call("responses", request, "one")
            assert first["status"] == "completed", first["status"]
            assert call("responses", request, "one")["id"] == first["id"]
            before = call("zap/session")
            assert before["memory_target_tokens"] == 8192 and before["policy"] == "model"
            print("Committed one turn and retried it without a second generation.", flush=True)
        with worker(Path(temp), "second", chat) as call:
            restored = call("zap/session")
            for name in ("checkpoint_revision", "response_id", "active_tokens"):
                assert restored[name] == before[name], name
            second = call("responses", dict(model=MODEL, previous_response_id=first["id"],
                          input="What was the code? Reply with just the digits.",
                          temperature=0, max_output_tokens=128), "two")
            assert second["previous_response_id"] == first["id"]
            assert "87341" in json.dumps(second["output"]), second["output"]
            after = call("zap/session")
            assert after["checkpoint_revision"] == before["checkpoint_revision"] + 1
            print("Restored the checkpoint and recovered 87341 from a protected user turn.")
            print("Active tokens:", after["active_tokens"], "Model zaps:", after["model_zap_commits"])


if __name__ == "__main__":
    main()

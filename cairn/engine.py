"""A private stdin session. The caller owns the GPU lease for its whole lifetime."""
import json
from pathlib import Path
import subprocess
import sys
import time

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
LOW_BUDGET = 4096


def low_reply(engine, codec, ids, cap, emit, *, prefilled=False):
    """Keep the private think block out of both the tool parser and the text stream.

    APPEND commits every pick except its last. At the budget boundary, carry
    that pick exactly once. Insert a close only if Qwen hasn't emitted one.
    Record both physical receipts, plus one logical completion for Pi.
    """
    if cap <= LOW_BUDGET + 1 or engine.live + len(ids) + cap > engine.context:
        raise ValueError("Low effort needs room for reasoning, closure and an answer")
    opening, = codec.tok.encode("<think>", parse_special=True)
    close, = codec.tok.encode("</think>", parse_special=True)
    if not prefilled and ids[-1] != opening:
        raise ValueError("Missing Qwen reasoning prompt")
    thinking = not prefilled
    reasoning = 0

    def consume(token):
        nonlocal thinking, reasoning
        if thinking:
            if token == close:
                thinking = False
            elif token != codec.end:
                reasoning += 1
        elif token in (opening, close):
            raise RuntimeError("Unexpected second thinking block")
        else:
            emit(token)

    limit = cap if prefilled else LOW_BUDGET
    answer = engine.append(ids, limit, consume)
    parts = [dict(engine.turns[-1], cap=limit)]
    forced = False
    if parts[0]["finish"] == "length" and not prefilled:
        if len(answer) != limit or answer[-1] == codec.end:
            raise RuntimeError("Unexpected reasoning boundary")
        suffix = [answer[-1]]
        if thinking:
            forced = True
            suffix.append(close)
            answer.append(close)
            consume(close)
        remaining = cap - len(answer)
        answer.extend(engine.append(suffix, remaining, consume))
        parts.append(dict(engine.turns[-1], cap=remaining))
    if thinking:
        raise RuntimeError("Qwen stopped inside private reasoning")
    turn = dict(parts[-1], parts=parts, reasoning=reasoning, forced_close=forced,
                prefilled=prefilled, budget=LOW_BUDGET, cap=cap, generated=len(answer),
                reused=parts[0]["reused"], read=len(ids),
                prompt_ms=sum(p["prompt_ms"] for p in parts),
                decode_ms=sum(p["decode_ms"] for p in parts))
    return answer, turn


class Codec:
    def __init__(self, runtime, pack):
        sys.path.insert(0, str(runtime))
        from serve.engine.modelfile import ModelFile, tokenizer_files
        from serve.server import tokenizer_of
        from serve.models.qwen4_encoding import Qwen4ChatEncoder

        mf = ModelFile(str(pack))
        self.tok = tokenizer_of(tokenizer_files(mf))
        self.encoder = Qwen4ChatEncoder()
        self.end = json.loads(mf.read("meta"))["gguf_kv"]["tokenizer.ggml.eos_token_id"]
        if self.tok.encode("<|im_end|>", parse_special=True) != [self.end]:
            raise ValueError("Unexpected Qwen turn delimiter")
        self.newline, = self.tok.encode("\n")

    def render(self, role, content):
        # The official encoder prepends the effort system turn on every
        # invocation. Include it once. Keep segment cuts and plain text.
        segments = self.encoder.encode([dict(role=role, content=content)], None,
                                       reasoning_effort="off", add_generation_prompt=role == "user")
        ids = []
        started = role == "system"
        for seg in segments:
            started |= seg.tag == "user/role"
            if started:
                ids.extend(self.tok.encode(seg.text, parse_special=seg.allow_special))
        if not ids:
            raise ValueError("Unexpected Qwen4 template")
        return ids

    def pad(self, tokens):
        return [self.newline] * (-tokens % 4)


class Engine:
    prompt_cache = 1

    def __init__(self, runtime, pack, context, log):
        self.live = self.rev = 0
        self.edits = []
        self.turns = []
        self.context = context
        self.args = [str(Path(runtime) / "bin/basalt.exe"), "--serve", "--model", str(pack),
                     "--max-context", str(context), "--kv", "int8", "--spec", "0", "--suffix-draft", "0",
                     "--max-running", "1", "--prompt-cache", str(self.prompt_cache), "--prompt-cache-every", "0",
                     "--conversation-cache-mib", "0", "--conversation-cache-disk-mib", "0",
                     "--vram-reserve-mib", "1200"]
        self.process = subprocess.Popen(self.args, cwd=runtime, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=log, text=True, encoding="utf-8", creationflags=NO_WINDOW)

    def send(self, line):
        self.process.stdin.write(line + "\n")
        self.process.stdin.flush()

    def read(self, *expected):
        while line := self.process.stdout.readline():
            parts = line.split()
            if (not parts or parts[0] in ("INFO", "PP", "PL", "RESUME", "REUSED", "CONV")
                    or line.startswith("auto flags: ") or parts[0].startswith("X")):
                continue
            if parts[0] not in expected:
                raise RuntimeError(f"Unexpected Basalt response: {line[:160]}")
            return parts
        raise RuntimeError("Engine stopped. See the isolated engine log")

    def start(self):
        if int(self.read("READY")[1]) < self.context:
            raise RuntimeError("Engine offered a smaller context")
        self.send("CAIRN")
        if self.read("CAIRN") != ["CAIRN", "0", "0"]:
            raise RuntimeError("Expected new session")

    def append(self, ids, cap, on_token=None):
        if cap <= 0 or not ids or self.live + len(ids) + cap > self.context:
            raise ValueError("Invalid append or insufficient room")
        self.send(f"APPEND {self.rev} {self.live} {cap} " + ",".join(map(str, ids)))
        out = []
        while (part := self.read("T", "CAIRN"))[0] == "T":
            out.append(int(part[1]))
            if on_token is not None:
                on_token(out[-1])
        rev, cells = map(int, part[1:])
        done = self.read("DONE")
        prompt = self.live + len(ids)
        if (rev != self.rev + 1 or not 0 < len(out) <= cap or int(done[1]) != len(out)
                or int(done[2]) != prompt or int(done[8]) != self.live or int(done[14]) != len(ids)
                or int(done[7]) or cells != prompt + len(out) - 1 or done[5] == "cancel"):
            raise RuntimeError(f"Unverified continuation, discard session: {part}, {done}")
        self.turns.append(dict(reused=self.live, read=len(ids), generated=len(out), live=cells,
                               prompt_ms=float(done[3]), decode_ms=float(done[4]), finish=done[5]))
        self.rev, self.live = rev, cells
        return out

    def zap(self, spans):
        start = time.perf_counter()
        self.send(f"ZAP {self.rev} {self.live} " + " ".join(f"{a} {b}" for a, b in spans))
        rev, cells, before, after = map(int, self.read("ZAPPED")[1:])
        if rev != self.rev + 1 or cells != self.live - sum(b-a for a, b in spans):
            raise RuntimeError("Invalid edit receipt, discard this session")
        self.edits.append(dict(before=self.live, after=cells, spans=spans, mapped_before=before, mapped_after=after,
                               ms=round(1000 * (time.perf_counter() - start), 3)))
        self.rev, self.live = rev, cells

    def close(self):
        try:
            if self.process.poll() is None:
                self.send("QUIT")
                self.process.wait(timeout=15)
        except (subprocess.TimeoutExpired, OSError):
            if self.process.poll() is None:
                self.process.kill()
                self.process.wait()
        finally:
            try:
                self.process.stdin.close()
            except OSError:
                # Windows can flush a broken pipe after cancellation. Do not mask
                # the original failure once we have observed process exit.
                if self.process.poll() is None:
                    raise
            finally:
                self.process.stdout.close()


class Session:
    def __init__(self, engine, codec, ledger, instruction):
        self.engine, self.codec, self.ledger = engine, codec, ledger
        system = codec.render("system", instruction)
        self.system = system + codec.pad(len(system))

    def ask(self, text, cap=128, *, ticket=False):
        """Normal user turns are protected. A ticket opts an entire pair into retirement."""
        c, log, engine = self.codec, self.ledger, self.engine
        body = c.render("user", text)
        first = not log.blocks
        fresh = (self.system if first else log.pending) + body
        log.reserve(engine, len(fresh), cap)
        answer = engine.append(fresh, cap)
        if first:
            log.record(len(self.system), [])
        pending = [answer[-1]]
        if answer[-1] != c.end:
            pending.append(c.end)
        pending.append(c.newline)
        used = len(body) + len(answer) - 1
        pending.extend(c.pad(used + len(pending)))
        log.record(used + len(pending), pending, protected=not ticket)
        if log.live != engine.live:
            raise RuntimeError("Invalid pending-token accounting")
        return c.tok.decode(answer[:-1] if answer[-1] == c.end else answer)

import os
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import mlx.core as mx

from zap.chat import END, EOS, MODEL, TEXT, THINK, Chat
from zap.ledger import Block, plan
from zap.native import NativeState


@dataclass
class Tape:
    ids: list[int]
    state: NativeState


class Lab:
    def __init__(self, engine):
        self.engine = engine
        self.chat = Chat(None, engine.tokenizer)
        self.encode = self.chat.encode
        self.decode = self.chat.decode
        self.labels = "ABCD"
        self.choice_ids = [self.encode(letter)[0] for letter in self.labels]
        assert all(self.encode(letter) == [i] for letter, i in zip(self.labels, self.choice_ids))
        self.answer_start = self.encode(MODEL + TEXT)
        self.end = self.encode(END + EOS)

    def prefix(self, instruction):
        return self.encode(self.chat._render([{"role": "system", "content": instruction}],
                                             reasoning_effort="medium"))

    def message(self, role, content, name=None):
        msg = {"role": role, "content": content}
        if name is not None:
            msg["name"] = name
        return self.chat._framed(msg)

    def output(self, text, thinking=False):
        return self.encode(MODEL + (THINK if thinking else TEXT) + text + END + EOS)

    def repeat(self, phrase, count, thinking=False):
        tokens = self.encode(phrase)
        passage = (tokens * (count // len(tokens) + 1))[:count]
        return self.encode(MODEL + (THINK if thinking else TEXT)) + passage + self.end

    def prime(self, tokens):
        return Tape(list(tokens), self.engine.prefill(self.engine.empty(), tokens))

    def append(self, tape, tokens):
        return Tape(tape.ids + tokens, self.engine.prefill(tape.state, tokens))

    def zap(self, tape, *spans):
        blocks = {str(i): Block(str(i), "study", (span,)) for i, span in enumerate(spans)}
        deletion = plan(len(tape.ids), blocks, list(blocks))
        state, metrics = self.engine.compact(tape.state, deletion)
        ids = [token for a,b in deletion.retained for token in tape.ids[a:b]]
        assert self.engine.length(state.cache) == len(ids)
        return Tape(ids, state), metrics

    def clone(self, tape):
        deletion = plan(len(tape.ids), {"clone": Block("clone", "study", ())}, ["clone"])
        state, _ = self.engine.compact(tape.state, deletion)
        return Tape(tape.ids, state)

    def generate(self, tape, prompt, count, force_text=False):
        if force_text:
            prompt = prompt + self.answer_start
        pre = self.append(tape, prompt[:-1])
        result = self.engine.generate(pre.state, pre.ids, prompt[-1], count)
        ids = result.tokens
        self.chat._split(self.answer_start + ids if force_text else ids)
        _, answer, reasoning = self.chat.parsed
        ending = [] if ids[-1:] == self.engine.stop else self.end
        post = Tape(pre.ids + [prompt[-1]] + ids, result.state)
        continuation = (self.answer_start if force_text else []) + ids + ending
        return self.append(post, ending), continuation, answer, reasoning

    def query(self, question, choices):
        options = "\n".join(f"{letter}. {choice}" for letter, choice in zip(self.labels, choices))
        return self.message("user", question + "\n" + options +
                            "\nReply with just the letter A, B, C, or D.") + self.answer_start

    def score(self, tape, query, expected, commit=False):
        with mx.stream(self.engine.stream):
            ids = mx.array([query], dtype=mx.uint32)
            h = self.engine.model.model(ids, tape.state.cache, None, {})
            h_last = h[:, -1:, :]
            logits = self.engine.model.logits_from_hidden(h_last)[0, 0]
            subset = logits[mx.array(self.choice_ids)].astype(mx.float32)
            probs = mx.softmax(subset)
            greedy = mx.argmax(logits)
            mx.eval(probs, greedy, h_last)
            rank = int(mx.argmax(subset).item())
            p = probs.tolist()
        if commit:
            with mx.stream(self.engine.stream):
                end = mx.array([[self.choice_ids[rank], *self.end]], dtype=mx.uint32)
                mx.eval(self.engine.model.model(end, tape.state.cache, None, {}))
            tape.ids = tape.ids + query + [self.choice_ids[rank], *self.end]
            tape.state = NativeState(tape.state.cache)
        return {"selected": rank, "correct": rank == expected, "p_correct": p[expected],
                "p_choices": p, "greedy_is_choice": int(greedy.item()) in self.choice_ids,
                "greedy_correct": int(greedy.item()) == self.choice_ids[expected]}, h_last


def record(file, row):
    import json

    file.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    file.flush()


def token_hash(ids):
    return sha256(",".join(map(str, ids)).encode()).hexdigest()


RUNTIME = Path(os.environ.get("INKLING_RUNTIME", Path.home() / "Library/Application Support/Zap"))

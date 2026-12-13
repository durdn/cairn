"""Time the existing voluntary reminder against recent real tool-result sizes."""

import json
from collections import deque

from zap.action_lora import install
from zap.chat import Chat
from .hardening_run import persist, run
from .work_orders import crossover_job


class TrendReminder(Chat):
    def __init__(self, *args):
        super().__init__(*args)
        self.levels = deque(maxlen=3)
        self.pressure = False
        self.notice_log = []

    def _memory_notice(self, inputs):
        if not any(part.kind == "tool_result" for part in inputs):
            return ""
        live = len(self.session.tokens) + sum(len(part.tokens) for part in inputs)
        target = self.length_policy.target_tokens
        self.levels.append(live)
        # Wait for two consecutive forecasts. Each forecasts three result
        # steps ahead from the mean slope over the last two intervals.
        predicted = live
        if len(self.levels) == 3:
            predicted += 1.5 * (live - self.levels[0])
        pressure = predicted >= target and live >= 0.8 * target
        cue = pressure and self.pressure
        self.pressure = pressure
        self.notice_log.append({"live": live, "forecast": predicted, "shown": cue})
        return super()._memory_notice(inputs) if cue else ""


def run_pair(engine, coach, out, original, selected, weights):
    path = out / "trend-reminder.jsonl"
    done = (
        {r["arm"] for r in map(json.loads, path.read_text().splitlines())}
        if path.exists()
        else set()
    )
    for arm in ("current", selected):
        if arm in done:
            continue
        engine.model.lm_head = original
        if arm != "current":
            install(engine.model, engine.tokenizer, weights)
        print("trend reminder", arm, flush=True)
        row = run(
            engine,
            crossover_job(True),
            arm,
            coach,
            out,
            "trend cue",
            chat_type=TrendReminder,
        )
        persist(path, row)
        print(
            row["main"],
            row["audit"],
            sum(n["shown"] for n in row["notices"]),
            flush=True,
        )

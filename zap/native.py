import json
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import mlx.core as mx
from mlx_lm.generate import BatchGenerator
from omlx.patches.inkling2.vlm import load as load_inkling
from omlx.patches.inkling2.dspark import load_inkling2_dspark_drafter
from omlx.patches.mlx_lm_mtp import apply_mlx_lm_mtp_patch
from omlx.speculative.dflash import attach_drafter, load_dflash_drafter
from omlx.speculative.dflash.variants import project_context
from omlx.utils.model_loading import maybe_apply_pre_load_patches
from omlx.utils.sampling import make_sampler

from .surgery import DraftHistory, compact_target, stock_draft_history

VERSIONS = {
    "omlx": "0.8.6rc1", "mlx": "0.32.5", "mlx-lm": "0.32.3.dev8+g0d4d3d04f",
    "mlx-vlm": "0.8.1", "transformers": "5.25.1",
}


class Cancelled(Exception):
    pass


@dataclass
class NativeState:
    cache: list
    history: DraftHistory | None = None


@dataclass
class Completion:
    tokens: list[int]
    state: NativeState
    reason: str
    metrics: dict
    first_logprobs: mx.array


class Native:
    def __init__(self, target: Path, external_draft: Path | None = None):
        installed = {package: version(package) for package in VERSIONS}
        if installed != VERSIONS:
            raise RuntimeError(f"unsupported runtime versions: {installed}")
        config = json.loads((target / "config.json").read_text())
        if config["model_type"] != "inkling2_loop":
            raise ValueError("Zap requires the looped Inkling 2 Mini checkpoint")
        maybe_apply_pre_load_patches(str(target), for_vlm=True)
        if not apply_mlx_lm_mtp_patch():
            raise RuntimeError("the oMLX verification hooks failed to load")
        self.model, processor = load_inkling(target)
        self.tokenizer = processor.tokenizer
        self.layout = self.model.model.cache_layout()
        if len(self.layout) != 48 or sum(kv is not None for kv, _ in self.layout) != 8:
            raise RuntimeError("expected 48 visits and eight full-attention caches")
        self.global_slots = [key for key, _ in self.layout if key is not None]
        self.conv_width = self.model.args.text.sconv_kernel_size - 1
        if external_draft is None:
            self.drafter = load_inkling2_dspark_drafter(target, self.model)
        else:
            self.drafter = load_dflash_drafter(
                str(external_draft), self.model, tokenizer=self.tokenizer,
                block_size=7, verify_mode="dflash",
            )
            self.drafter.context_copy = True
        if list(self.drafter.target_layer_ids) != [5, 23, 41, 48]:
            raise RuntimeError("unexpected Inkling draft capture layout")
        self.stop = self.tokenizer.encode("<|content_model_end_sampling|>", add_special_tokens=False)
        if len(self.stop) != 1:
            raise RuntimeError("unrecognized Inkling EOS")
        self.stream = mx.new_stream(mx.default_device())
        attach_drafter(self.model, self.drafter)

    def freeze(self, state, put, **pages):
        from .native_checkpoint import freeze
        return freeze(self, state, put, **pages)

    def thaw(self, record, get, length):
        from .native_checkpoint import thaw
        return thaw(self, record, get, length)

    def empty(self):
        return NativeState(self.model.make_cache())

    def length(self, cache):
        offsets = {int(cache[key].offset) for key in self.global_slots}
        if len(offsets) != 1:
            raise RuntimeError("target visit offsets disagree")
        return offsets.pop()

    def _bind(self, uid, position, history):
        # Private equivalent of bind_uid's projected-context restore. Never
        # enter prepare_request, release_request(tokens=...), or SSD caching.
        row = self.drafter._row(uid)
        row.end = position
        row.fed = position
        if history is not None:
            if history.end != position:
                raise RuntimeError("invalid private draft restore frontier")
            row.fed = history.start
            row.restored = history.rows
        return row

    def _capture(self, cache, row_uid, tokens):
        ids = mx.array([tokens], dtype=mx.uint32)
        capture = dict.fromkeys(self.drafter.target_layer_ids)
        hidden = self.model.model(ids, cache, None, capture)
        self.drafter.seed(row_uid, list(capture.values()))
        # Evaluate the complete forward before handing off to a decode row.
        mx.eval(hidden, [cache[key].state for key, _ in self.layout if key is not None])

    def _history(self, row, end):
        return stock_draft_history(self.drafter, row, end, project_context)

    def prefill(self, state, tokens, cancelled=lambda: False):
        if not tokens:
            return state
        with mx.stream(self.stream):
            uid = -1
            start = self.length(state.cache)
            row = self._bind(uid, start, state.history)
            try:
                for i in range(0, len(tokens), 512):
                    if cancelled():
                        raise Cancelled()
                    self._capture(state.cache, uid, tokens[i:i + 512])
                end = start + len(tokens)
                if self.length(state.cache) != end:
                    raise RuntimeError("prefill did not commit its full suffix")
                return NativeState(state.cache, self._history(row, end))
            finally:
                self.drafter.release([uid])

    def generate(self, state, previous, anchor, max_tokens, temperature=0.0,
                 top_p=1.0, cancelled=lambda: False, oracle=False):
        with mx.stream(self.stream):
            return self._generate(state, previous, anchor, max_tokens, temperature,
                                  top_p, cancelled, oracle)

    def _generate(self, state, previous, anchor, max_tokens, temperature, top_p,
                  cancelled, oracle):
        if self.length(state.cache) != len(previous):
            raise RuntimeError("target cache disagrees with committed token IDs")
        sampler = make_sampler(temp=temperature, top_p=top_p)
        # A fresh native generator owns the row through the verified EOS or cap.
        batch = BatchGenerator(self.model, completion_batch_size=1, prefill_batch_size=1,
                               stop_tokens=[self.stop], sampler=sampler, stream=self.stream)
        self.model._omlx_mtp_decode_enabled = not oracle
        emitted = []
        stats = first = None
        started = perf_counter()
        try:
            uid, = batch.insert([[anchor]], max_tokens=[max_tokens], caches=[state.cache],
                                all_tokens=[list(previous)], samplers=[sampler])
            row = self._bind(uid, len(previous), state.history)
            while True:
                if cancelled():
                    raise Cancelled()
                responses = batch.next_generated()
                mtp = getattr(batch._generation_batch, "_omlx_mtp_state", None)
                if mtp is not None:
                    stats = mtp.stats
                if not responses:
                    raise RuntimeError("native generator lost its private row")
                for response in responses:
                    emitted.append(int(response.token))
                    if first is None:
                        first = response.logprobs
                    if response.finish_reason:
                        break
                else:
                    continue
                break
            if not oracle and stats is None and len(emitted) > 2:
                raise RuntimeError("native speculative verification did not activate")
            cache = response.prompt_cache
            expected = len(previous) + 1 + len(emitted)
            if list(response.all_tokens) != [*previous, anchor, *emitted]:
                raise RuntimeError("native token ledger differs from emitted tokens")
            end = self.length(cache)
            if end not in (expected - 1, expected):
                raise RuntimeError(f"unexpected cache frontier {end}; expected {expected}")
            history = self._history(row, end)
            result = NativeState(cache, history)
            if end < expected:
                # Singleton verification can emit a final token one step ahead.
                result = self.prefill(result, emitted[-1:], cancelled)
            metrics = {
                "decode_seconds": perf_counter() - started,
                "draft_proposed": (sum(stats.depth_drafted) + stats.copy_drafted) if stats else 0,
                "draft_accepted": (stats.accepts + stats.copy_accepted) if stats else 0,
                "verification_cycles": stats.cycles if stats else 0,
            }
            metrics["decode_tokens_per_second"] = len(emitted) / metrics["decode_seconds"]
            return Completion(emitted, result, response.finish_reason, metrics, first)
        finally:
            batch.close()
            self.drafter.clear()
            self.model._omlx_mtp_decode_enabled = True

    def compact(self, state, deletion):
        with mx.stream(self.stream):
            mx.synchronize(self.stream)
            target = self.model.make_cache()
            metrics = compact_target(self.layout, state.cache, target, deletion, self.conv_width)
            started = perf_counter()
            history = state.history.compact(deletion) if state.history is not None else None
            metrics.update(
                draft_rebuild_method="committed_captures",
                draft_rebuild_ms=(perf_counter() - started) * 1000,
                draft_seed_rows=0 if history is None else history.rows.shape[1],
                live_target_replay_tokens=0, scratch_target_tokens=0,
                mlx_active_bytes=mx.get_active_memory(), mlx_peak_bytes=mx.get_peak_memory(),
            )
            return NativeState(target, history), metrics

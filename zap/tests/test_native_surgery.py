import unittest

from zap.ledger import Block, plan


class NativeCacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import mlx.core as mx
        except ImportError as exc:
            if "No Metal device available" in str(exc):
                raise unittest.SkipTest(str(exc)) from exc
            raise
        cls.mx = mx

    def test_middle_delete_retains_allocated_payload_and_underfills_local(self):
        from mlx_lm.models.cache import ArraysCache, KVCache
        from omlx.patches.inkling2 import cache as windows
        from zap.surgery import DraftHistory, compact_target

        mx = self.mx
        n = 24
        retained = [0, 1, 20, 21, 22, 23]
        layout = [(0, 1), (None, 2)]
        original = [KVCache(), ArraysCache(4), windows.ArraysCache(window=8)]
        target = [KVCache(), ArraysCache(4), windows.ArraysCache(window=8)]
        payload = mx.arange(32, dtype=mx.float32).reshape(1, 1, 32, 1)
        original[0].state = (payload, payload * 2, n)
        local = payload[:, :, 16:24]
        original[2][windows.KEYS] = local
        original[2][windows.VALUES] = local * 2
        original[2][windows.PADDING] = mx.zeros((1,), dtype=mx.int32)
        conv = mx.ones((1, 2, 2))
        original[1][0] = conv
        original[2][windows.CONV] = conv
        deletion = plan(n, {"doc": Block("doc", "tool", ((2, 20),))}, ["doc"])
        metrics = compact_target(layout, original, target, deletion, conv_width=2)
        self.assertEqual(original[0].offset, n)
        self.assertEqual(target[0].offset, len(retained))
        self.assertEqual(target[0].keys.flatten().tolist(), retained)
        self.assertEqual(target[0].values.flatten().tolist(), [2 * p for p in retained])
        self.assertEqual(target[0].keys.shape[2], len(retained))
        self.assertEqual(target[2][windows.KEYS].flatten().tolist(), [20, 21, 22, 23])
        self.assertEqual(metrics["missing_local_rows"], 2)
        self.assertEqual(metrics["conv_resets"], 0)

        draft = DraftHistory(mx.arange(16, 24).reshape(1, 8, 1), 24).compact(deletion)
        self.assertEqual((draft.start, draft.end), (2, 6))
        self.assertEqual(draft.rows.flatten().tolist(), [20, 21, 22, 23])
        new = mx.array([[[[24.0]]]])
        attended, _, padding = windows.append(target[2], new, new * 2)
        self.assertEqual(attended.flatten().tolist(), [20, 21, 22, 23, 24])
        self.assertIsNone(padding)

    def test_checkpoint_reuses_only_complete_surviving_pages(self):
        from hashlib import sha256
        from types import SimpleNamespace
        from mlx_lm.models.cache import ArraysCache, KVCache
        from zap.native import NativeState
        from zap.native_checkpoint import freeze, thaw

        mx = self.mx

        def make_cache():
            return [KVCache(), ArraysCache(4)]

        engine = SimpleNamespace(
            layout=[(0, 1)],
            stream=mx.default_stream(mx.default_device()),
            model=SimpleNamespace(make_cache=make_cache),
            length=lambda cache: cache[0].offset,
        )
        chunks = {}

        def put(data):
            key = sha256(data).hexdigest()
            chunks[key] = data
            return key

        rows = mx.arange(1300 * 512, dtype=mx.float32).reshape(1, 1, 1300, 512)
        state = NativeState(make_cache(), None)
        state.cache[0].state = rows, -rows, 1300
        first = freeze(engine, state, put)
        # A zap shifts everything after row 600. Only the first 512-token
        # page of each global tensor fits entirely before that boundary.
        kept = mx.concatenate([rows[:, :, :600], rows[:, :, 900:]], axis=2)
        state.cache[0].state = kept, -kept, 1000
        reused = []
        incremental = freeze(
            engine, state, put, previous=first, unchanged=600, retain=reused.append
        )
        self.assertEqual(reused, [spec[4][0] for spec in first["caches"][0][0]])
        self.assertEqual(incremental, freeze(engine, state, put))
        loaded = thaw(engine, incremental, chunks.__getitem__, 1000)
        self.assertTrue(mx.array_equal(loaded.cache[0].keys, kept).item())
        self.assertTrue(mx.array_equal(loaded.cache[0].values, -kept).item())

    def test_tail_overlap_resets_convolution_and_retains_only_surviving_captures(self):
        from mlx_lm.models.cache import ArraysCache, KVCache
        from zap.surgery import DraftHistory, compact_target

        mx = self.mx
        original = [KVCache(), ArraysCache(4)]
        target = [KVCache(), ArraysCache(4)]
        payload = mx.arange(8, dtype=mx.float32).reshape(1, 1, 8, 1)
        original[0].state = (payload, payload, 8)
        original[1][0] = mx.ones((1, 2, 2))
        deletion = plan(8, {"tail": Block("tail", "reasoning", ((5, 8),))}, ["tail"])
        metrics = compact_target([(0, 1)], original, target, deletion, conv_width=2)
        self.assertEqual(target[0].keys.flatten().tolist(), [0, 1, 2, 3, 4])
        self.assertEqual(target[1][0].sum().item(), 0)
        self.assertEqual(original[1][0].sum().item(), 4)
        self.assertEqual(metrics["conv_resets"], 1)
        self.assertIsNone(DraftHistory(mx.arange(5, 8).reshape(1, 3, 1), 8).compact(deletion))
        draft = DraftHistory(mx.arange(4, 8).reshape(1, 4, 1), 8).compact(deletion)
        self.assertEqual(draft.rows.item(), 4)


if __name__ == "__main__":
    unittest.main()

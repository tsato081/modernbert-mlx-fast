"""Regression tests for the training API."""

import unittest
from unittest.mock import patch

import mlx.core as mx

from modernbert_mlx import local_attention
from modernbert_mlx.kernels import attention


class LocalAttentionTest(unittest.TestCase):
    def test_training(self):
        mx.random.seed(7)
        for length in (1, 64, 65, 128, 129, 256, 257, 384, 385, 512, 513, 1024, 1025):
            with self.subTest(length=length):
                shape = (2, 12, length, 64)
                inputs = [mx.random.normal(shape, dtype=mx.bfloat16) for _ in range(3)]
                dy = mx.random.normal(shape, dtype=mx.bfloat16)
                i = mx.arange(length)
                mask = mx.stack([i < length, i < length // 2])

                def reference(q, k, v):
                    scores = (q / 8) @ k.swapaxes(-1, -2)
                    valid = mask[:, None, None, :] & (mx.abs(i[:, None] - i) < 65)
                    scores = mx.where(valid, scores, mx.finfo(mx.bfloat16).min)
                    return mx.softmax(scores, axis=-1, precise=True) @ v

                expected, grads = mx.vjp(reference, inputs, [dy])
                engines = ["auto", "dense"]
                if length > 64 and mx.metal.is_available() and mx.default_device() == mx.gpu:
                    engines.append("metal")
                for engine in engines:

                    def attend(q, k, v):
                        return local_attention(q, k, v, mask, engine=engine)

                    output, actual = mx.vjp(attend, inputs, [dy])
                    for a, b in zip(expected + grads, output + actual, strict=True):
                        self.assertTrue(mx.array_equal(a, b).item(), engine)

    @unittest.skipUnless(mx.metal.is_available(), "Metal required")
    def test_split_batch(self):
        length = 257
        shape = (3, length, 12, 64)
        tensors = [mx.random.normal(shape, dtype=mx.bfloat16).swapaxes(1, 2) for _ in range(4)]
        mask = mx.arange(length)[None, :] < mx.array([length, 0, 110])[:, None]

        def compare(engine):
            def attend(q, k, v):
                return local_attention(q, k, v, mask, engine=engine)

            outputs, grads = mx.vjp(attend, tensors[:3], tensors[3:])
            return outputs + grads

        # Force two samples in the first chunk and one in the last.
        with patch.object(attention, "_MAX_SCORE_ELEMENTS", 2 * 12 * length**2):
            actual = compare("metal")
        for a, b in zip(actual, compare("dense"), strict=True):
            self.assertTrue(mx.array_equal(a, b).item())

    @unittest.skipUnless(mx.metal.is_available(), "Metal required")
    def test_long_window_normalization(self):
        # The first two rows suffice to test the >4096 path and an empty SIMD group.
        length = 4097
        x = mx.random.normal((1, 1, 2, length), dtype=mx.bfloat16)
        mask = mx.arange(length)[None, None, None, :] < mx.array([65, 0]).reshape(1, 1, 2, 1)
        expected = mx.softmax(mx.where(mask, x, mx.finfo(x.dtype).min), axis=-1, precise=True)
        actual = attention._window_kernel()(
            inputs=[x, mask],
            grid=(64, 1, 1),
            threadgroup=(64, 1, 1),
            output_shapes=[x.shape],
            output_dtypes=[x.dtype],
        )[0]
        self.assertTrue(mx.array_equal(expected, actual).item())

    @unittest.skipUnless(mx.metal.is_available(), "Metal required")
    def test_window_score_extremes(self):
        length = 257
        i = mx.arange(length)
        mask = (mx.abs(i[:, None] - i) <= 64)[None, None]
        q = mx.zeros((1, 12, length, 64), mx.bfloat16)
        k = mx.ones_like(q)
        v = mx.ones_like(q)
        q[:, 0, :, 0] = mx.finfo(q.dtype).min
        q[:, 1, :, 0] = float("nan")
        scores = q @ k.swapaxes(-1, -2)
        expected = (
            mx.softmax(mx.where(mask, scores, mx.finfo(q.dtype).min), axis=-1, precise=True) @ v
        )
        actual = attention.fast(mask, local=True)(q, k, v)
        self.assertTrue(mx.array_equal(expected, actual, equal_nan=True).item())

    def test_invalid_inputs(self):
        x = mx.zeros((1, 12, 64, 64), dtype=mx.bfloat16)
        mask = mx.ones((1, 64), dtype=mx.bool_)
        with self.assertRaises(ValueError):
            local_attention(x, x, x, mask, engine="metal")
        with self.assertRaises(ValueError):
            local_attention(x, x, x, mask[:, :1])
        long = mx.zeros((1, 12, 8193, 64), dtype=mx.bfloat16)
        with self.assertRaises(ValueError):
            local_attention(long, long, long, mx.ones((1, 8193), dtype=mx.bool_))
        with self.assertRaises(TypeError):
            local_attention(x.astype(mx.float32), x, x, mask)
        with self.assertRaises(ValueError):
            local_attention(x, x[:, :1], x, mask)

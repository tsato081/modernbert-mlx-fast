"""Regression tests for the training API."""

import unittest

import mlx.core as mx

from modernbert_mlx import local_attention


class LocalAttentionTest(unittest.TestCase):
    def test_training(self):
        mx.random.seed(7)
        for length in (64, 65, 129, 257, 384, 385, 512, 513, 1024, 1025):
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

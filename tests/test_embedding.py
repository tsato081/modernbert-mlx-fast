"""Check the shared embedding gradient without downloading a model."""

import unittest

import mlx.core as mx
import numpy as np

from benchmark.mlx_common import ordered_lookup


class EmbeddingTest(unittest.TestCase):
    def test_repeated_ids_and_compact_table(self):
        # Unused rows, repeated padding, singletons and two equal-sized groups.
        ids = np.array([[1, 5, 7, 0, 0], [5, 1, 3, 0, 0]], dtype=np.int32)
        table = mx.arange(80, dtype=mx.float32).reshape(10, 8)
        grad = np.arange(80, dtype=np.float32).reshape(2, 5, 8) - 23
        expected = np.zeros(table.shape, dtype=np.float32)
        np.add.at(expected, ids, grad)
        used, inverse = np.unique(ids, return_inverse=True)

        def run(w, index):
            def forward(weights):
                return ordered_lookup(weights, mx.array(index))

            (out,), (dw,) = mx.vjp(forward, [w], [mx.array(grad)])
            np.testing.assert_array_equal(np.asarray(out), np.asarray(table)[ids])
            return np.asarray(dw)

        np.testing.assert_array_equal(run(table, ids), expected)
        compact = run(table[mx.array(used)], inverse.reshape(ids.shape).astype(np.int32))
        np.testing.assert_array_equal(compact, expected[used])

"""Check that length bucketing preserves examples and validation order."""

from unittest import TestCase

import numpy as np

from benchmark.common import batches, evaluate_batches


class BatchesTest(TestCase):
    def test_empty_bucket(self):
        for width in (32, 300):
            ids = np.zeros((2, width), np.int32)
            data = ids, ids.astype(bool), np.arange(2)
            ((tokens, mask, _),) = batches(data, 2, bucket=True)
            self.assertEqual(tokens.shape, (2, min(width, 128)))
            self.assertFalse(mask.any())

    def test_buckets(self):
        lengths = np.array([129, 2, 2, 301, 257, 128, 13])
        mask = np.arange(301) < lengths[:, None]
        labels = np.arange(len(lengths))
        ids = np.where(mask, labels[:, None], -1)
        data = ids, mask, labels
        for seed in (None, 42):
            seen = []
            for tokens, valid, rows in batches(data, 3, seed, bucket=True):
                seen.extend(rows)
                np.testing.assert_array_equal(valid.sum(axis=1), lengths[rows])
                np.testing.assert_array_equal(tokens[:, 0], rows)
                self.assertIn(tokens.shape[1], (128, 256, 301))
            self.assertCountEqual(seen, labels)

        def predict(inputs, valid):
            return np.stack([inputs[:, 0], valid.sum(axis=1)], axis=1)

        for bucket in (False, True):
            scores = evaluate_batches(predict, data, 3, bucket=bucket)
            np.testing.assert_array_equal(scores, predict(ids, mask))

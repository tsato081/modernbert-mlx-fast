"""Test device selection, projection routing and windowed AdamW."""

from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

import mlx.core as mx
import numpy as np
from mlx.optimizers import AdamW

from modernbert_mlx.adamw import FusedAdamW
from modernbert_mlx.attention import supported_device
from modernbert_mlx.kernels import projection
from modernbert_mlx.kernels.optimizer import eligible, unpack
from modernbert_mlx.kernels.updates import Updates
from modernbert_mlx.kernels.window import merge
from modernbert_mlx.model import EMBEDDING


class TrainingTest(TestCase):
    def test_selection(self):
        with (
            patch("platform.mac_ver", return_value=("26.5.1", "", "")),
            patch.object(mx, "__version__", "0.32.5"),
            patch.object(mx, "default_device", return_value=mx.gpu),
            patch.object(mx, "device_info", return_value={"device_name": "Apple M3 Ultra"}),
        ):
            self.assertTrue(supported_device())
            with patch.object(mx, "__version__", "0.32.2"):
                self.assertTrue(supported_device())
            with patch.object(mx, "__version__", "0.33.0"):
                self.assertFalse(supported_device())
            with patch.object(mx, "device_info", return_value={"device_name": "Apple M2"}):
                self.assertFalse(supported_device())
            with patch.object(mx, "default_device", return_value=mx.cpu):
                self.assertFalse(supported_device())

    def test_projection(self):
        w = mx.zeros((768, 768), dtype=mx.bfloat16)
        with (
            patch.object(projection, "project") as mpp,
            patch.object(projection, "linear") as linear,
        ):
            for batch, length, expected in [
                (4, 128, linear),
                (4, 192, mpp),
                (4, 193, linear),
                (4, 256, mpp),
                (8, 128, mpp),
                (8, 129, linear),
                (8, 384, mpp),
                (16, 64, mpp),
                (16, 65, mpp),
                (32, 65, mpp),
                (32, 384, mpp),
                (31, 384, mpp),
                (16, 384, mpp),
                (16, 385, mpp),
                (16, 1024, mpp),
                (16, 1025, mpp),
                (1, 8192, mpp),
                (4, 8192, mpp),
                (5, 8192, linear),
                (1, 8193, linear),
                (1, 384, linear),
                (1, 1024, mpp),
                (32, 1024, mpp),
                (33, 1024, linear),
            ]:
                x = mx.zeros((batch, length, 768), dtype=w.dtype)
                self.assertIs(projection.dispatch({"q.weight": w}, "q", x), expected.return_value)

    def test_projection_fallback(self):
        x = mx.zeros((16, 65, 768), mx.bfloat16)
        w = mx.zeros((768, 768), mx.bfloat16)
        with patch.object(projection, "project", side_effect=AssertionError):
            result = projection.dispatch({"q.weight": w, "q.bias": mx.ones(768)}, "q", x)
            self.assertTrue(mx.all(result == 1).item())
            with patch.object(projection, "linear") as linear:
                for inputs, weight in [
                    (x[:, 0], w),
                    (x.astype(mx.float32), w),
                    (x, w[:767]),
                    (x[:, :, :767], w[:, :767]),
                    (x, w.astype(mx.float32)),
                ]:
                    projection.dispatch({"q.weight": weight}, "q", inputs)
                    linear.assert_called_with({"q.weight": weight}, "q", inputs)
        with self.assertRaises(ValueError):
            projection.mpp(w, w[:767], False, True)

    @skipUnless(mx.metal.is_available(), "MPP requires Metal")
    def test_projection_gradients(self):
        # MPP is optional even on machines with Metal.
        try:
            probe = projection.project(
                mx.ones((16, 128, 768), mx.bfloat16), mx.ones((768, 768), mx.bfloat16)
            )
            mx.eval(probe)
        except RuntimeError as error:
            self.skipTest(str(error))
        mx.random.seed(42)
        for batch, length, a, b in (
            (4, 192, 768, 768),
            (16, 65, 768, 2304),
            (8, 384, 768, 6144),
            (8, 768, 3072, 768),
        ):
            with self.subTest(batch=batch, length=length, shape=(b, a)):
                x, w, dy = [
                    mx.random.normal(shape, dtype=mx.bfloat16)
                    for shape in ((batch, length, a), (b, a), (batch, length, b))
                ]
                ref, grads = mx.vjp(lambda x, w: x @ w.T, [x, w], [dy])
                actual, fast_grads = mx.vjp(projection.project, [x, w], [dy])
                for expected, result in zip(ref + grads, actual + fast_grads, strict=True):
                    self.assertTrue(mx.array_equal(expected, result).item())

    def test_merge_rejects_incompatible_buffers(self):
        table = mx.zeros((2, 768))
        slots = mx.array([0, -1])
        schedule = mx.zeros((1, 3))
        state = [table] * 3
        active = [table[:1]] * 3
        with self.assertRaises(ValueError):
            merge(state, schedule, slots, [table[:, :767]] * 3)
        with self.assertRaises(ValueError):
            merge(state, schedule, slots[:1], active)
        with self.assertRaises(ValueError):
            merge(state, schedule[:, :2], slots, active)

    def test_vector_alignment(self):
        self.assertTrue(eligible(mx.zeros(772)))
        self.assertFalse(eligible(mx.zeros(774)))

    def test_optimizer_options(self):
        for options in (dict(betas=(0.8, 0.9)), dict(eps=1e-5), dict(bias_correction=False)):
            with self.assertRaises(ValueError):
                FusedAdamW(1e-5, **options)

    @skipUnless(mx.metal.is_available(), "AdamW requires Metal")
    def test_updates(self):
        cfg = SimpleNamespace(learning_rate=1e-5, weight_decay=0.01)
        config = SimpleNamespace(
            hidden_size=768,
            num_attention_heads=12,
            intermediate_size=3072,
            sliding_window=64,
        )
        mx.random.seed(42)
        params = {
            EMBEDDING: mx.random.normal((9, 768)),
            "norm": mx.random.normal((772,)),
            "bias": mx.zeros((2,)),
        }
        fast = Updates(params, cfg, config)
        for invalid in ([], [[0]] * 33, [[-1]], [[9]], [[]], [[1.5]]):
            with self.assertRaises(ValueError):
                fast.begin_ids([np.array(ids) for ids in invalid])
        ref = AdamW(**vars(cfg), bias_correction=True)
        step = 0
        with self.assertRaises(RuntimeError):
            fast.update({}, cfg.learning_rate)
        # Include repeated padding IDs, a row idle for a full window and a partial final window.
        for rows in ([[0, 0, 1, 2]] * 32, [[0, 3, 4]] * 32, [[1, 4], [0, 5]]):
            batches = [np.array([ids], dtype=np.int32) for ids in rows]
            local = fast.begin_ids(batches)
            with self.assertRaises(RuntimeError):
                fast.weights()
            with self.assertRaises(RuntimeError):
                fast.begin_ids(batches)
            used = mx.array(sorted(set(sum(rows, []))))
            for ids, indices in zip(rows, local, strict=True):
                np.testing.assert_array_equal(np.array(used[indices]), [ids])
                step += 1
                rate = cfg.learning_rate * (1 - step / 67)
                ref.learning_rate = rate
                grad = mx.zeros_like(params[EMBEDDING])
                active = mx.array(sorted(set(ids)))
                grad[active] = mx.random.normal((active.size, 768))
                grads = {
                    EMBEDDING: grad,
                    "norm": mx.random.normal((772,)).astype(mx.bfloat16),
                    "bias": mx.random.normal((2,)).astype(mx.bfloat16),
                }
                # Apply the reference update to FP32 master weights.
                full = {k: g.astype(mx.float32) for k, g in grads.items()}
                params = ref.apply_gradients(full, params)
                pending = fast.update({**grads, EMBEDDING: grad[used]}, rate)
                mx.eval(params, ref.state, pending)
            for name, weight in fast.weights().items():
                np.testing.assert_array_equal(np.array(weight), np.array(params[name]))
                state = fast.opt.state[name]
                if name == "norm":
                    _, mean, variance = unpack(fast.params[name], weight.shape)
                    state = {"m": mean, "v": variance}
                for key in ("m", "v"):
                    np.testing.assert_array_equal(
                        np.array(state[key]), np.array(ref.state[name][key])
                    )

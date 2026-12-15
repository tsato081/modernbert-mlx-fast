"""Compare fused training operations with their MLX equivalents."""

from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn

from modernbert_mlx.kernels.attention import fast
from modernbert_mlx.kernels.geglu import packed_geglu
from modernbert_mlx.kernels.rotary import make
from modernbert_mlx.model import EMBEDDING, encode


@skipUnless(mx.metal.is_available(), "Training kernels require Metal")
class KernelTest(TestCase):
    def setUp(self):
        mx.random.seed(42)

    def compare(self, reference, optimized, inputs, cotangents):
        expected, gradients = mx.vjp(reference, inputs, cotangents)
        output, actual = mx.vjp(optimized, inputs, cotangents)
        for a, b in zip(expected + gradients, output + actual, strict=True):
            self.assertTrue(mx.array_equal(a, b).item())

    def test_global_attention(self):
        for length in (128, 513, 1025):
            shape = (1, 12, length, 64)
            mask = mx.arange(length)[None, None, None, :] < length - 5
            q, k, v, dy = [mx.random.normal(shape, dtype=mx.bfloat16) for _ in range(4)]

            def reference(q, k, v):
                return mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0, mask=mask)

            self.compare(reference, fast(mask, local=False), [q / 8, k, v], [dy])

    def test_geglu(self):
        def reference(x):
            gate, value = mx.split(x, 2, axis=-1)
            return nn.gelu(gate) * value

        x = mx.random.normal((2, 7, 6144), dtype=mx.bfloat16)
        dy = mx.random.normal((2, 7, 3072), dtype=x.dtype)
        self.compare(reference, packed_geglu, [x], [dy])

    def test_rotary(self):
        x = mx.random.normal((2, 129, 2304), dtype=mx.bfloat16)
        grads = [mx.random.normal((2, 12, 129, 64), dtype=x.dtype) for _ in range(3)]
        for theta in (10000, 160000):

            def reference(x):
                q, k, v = x.reshape(2, 129, 3, 12, 64).transpose(2, 0, 3, 1, 4)
                q, k = [
                    mx.fast.rope(t, 64, traditional=False, base=theta, scale=1.0, offset=0)
                    for t in (q, k)
                ]
                return q / 8, k, v

            self.compare(reference, make(theta), [x], grads)
            with self.assertRaises(ValueError):
                make(theta)(x[:, :, :-1])

    def test_cls_only(self):
        # Exercise the last-layer slice in a small encoder with unique IDs.
        config = SimpleNamespace(
            num_attention_heads=12,
            hidden_size=768,
            sliding_window=64,
            norm_eps=1e-5,
            layer_types=["sliding_attention", "full_attention"],
            rope_parameters={
                "sliding_attention": {"rope_theta": 10000},
                "full_attention": {"rope_theta": 160000},
            },
        )
        weights = {}
        for name in ("embeddings.norm", "layers.1.attn_norm", "final_norm"):
            weights[f"encoder.{name}.weight"] = mx.ones(768, mx.bfloat16)
        for i in range(2):
            prefix = f"encoder.layers.{i}."
            weights[prefix + "mlp_norm.weight"] = mx.ones(768, mx.bfloat16)
            for name, shape in [
                ("attn.Wqkv", (2304, 768)),
                ("attn.Wo", (768, 768)),
                ("mlp.Wi", (256, 768)),
                ("mlp.Wo", (768, 128)),
            ]:
                weights[prefix + name + ".weight"] = (mx.random.normal(shape) * 0.02).astype(
                    mx.bfloat16
                )
        ids = mx.arange(65)[None]
        mask = ids < 60

        def forward(table, optimized):
            return encode(
                {**weights, EMBEDDING: table},
                config,
                ids,
                mask,
                cls_only=True,
                metal_attention=optimized,
                metal_geglu=optimized,
                checkpoint_attention=optimized,
            )

        with patch.object(
            mx.fast, "scaled_dot_product_attention", wraps=mx.fast.scaled_dot_product_attention
        ) as sdpa:
            self.compare(
                lambda t: forward(t, False),
                lambda t: forward(t, True),
                [mx.random.normal((65, 768))],
                [mx.random.normal((1, 768), dtype=mx.bfloat16)],
            )
        self.assertEqual(sdpa.call_args.args[0].shape[2], 1)
        self.assertEqual(sdpa.call_args.args[1].shape[2], 65)

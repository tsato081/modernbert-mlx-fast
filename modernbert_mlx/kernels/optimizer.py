"""Packed FP32 AdamW state and BF16 compute weights for ModernBERT."""

from functools import cache, partial

import mlx.core as mx

from ..adamw import FusedAdamW, adam_kernel
from ..model import EMBEDDING

bf = mx.bfloat16


@partial(mx.compile, shapeless=True)
def base(p, g, h, v, *s):
    w, a, b = adam_kernel(p, g.astype(mx.float32), h, v, *s)
    return w, a, b, w.astype(bf)


def pack(p, h, v):
    return mx.stack([x.reshape(-1, 4) for x in (p, h, v)], axis=1)


def unpack(t, shape):
    return [t[:, k, :].reshape(shape) for k in range(3)]


@cache
def kernel():
    return mx.fast.metal_kernel(
        name="adam_vec",
        input_names=["x", "g", "s"],
        output_names=["y", "w"],
        source="""
#pragma clang fp contract(off)
    uint i = thread_position_in_grid.x;
    auto src = (device const float4*)x;
    auto dst = (device float4*)y;
    float4 weight = src[3 * i];
    float4 mean = src[3 * i + 1];
    float4 variance = src[3 * i + 2];
    float4 grad = float4(((device const bfloat4*)g)[i]);
    mean = 0.9f * mean + 0.1f * grad;
    variance = 0.999f * variance + 0.001f * (grad * grad);
    weight = weight * s[0] - (s[1] * mean) / (precise::sqrt(variance) * s[2] + 1.e-8f);
    dst[3 * i] = weight;
    dst[3 * i + 1] = mean;
    dst[3 * i + 2] = variance;
    ((device bfloat4*)w)[i] = bfloat4(weight);
""",
    )


def vec(x, g, s):
    return kernel()(
        inputs=[x, g, s],
        grid=(g.size // 4, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[x.shape, g.shape],
        output_dtypes=[mx.float32, bf],
    )


def eligible(x):
    return x.size >= 768 and x.size % 4 == 0


def init(p):
    return {
        k: pack(x, mx.zeros_like(x), mx.zeros_like(x)) if k != EMBEDDING and eligible(x) else x
        for k, x in p.items()
    }


class Vector(FusedAdamW):
    def init_single(self, parameter, state):
        if parameter.dtype != bf or not eligible(parameter):
            super().init_single(parameter, state)

    def apply_gradients(self, g, p):
        self.schedule = None
        self.cache = {}
        updated = super().apply_gradients(g, p)
        compute = {k: self.cache[id(v)] for k, v in p.items()}
        self.cache.clear()
        return updated, compute

    def apply_single(self, g, p, state):
        if p.ndim == 3:
            if self.schedule is None:
                a, b, c, d = self.scalars
                self.schedule = mx.stack([1 - a * b, c, d])
            w, self.cache[id(p)] = vec(p, g, self.schedule)
        elif g.dtype == mx.float32:
            w = super().apply_single(g, p, state)
            self.cache[id(p)] = w
        else:
            w, state["m"], state["v"], self.cache[id(p)] = base(
                p, g, state["m"], state["v"], *self.scalars
            )
        return w

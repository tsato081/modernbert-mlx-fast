"""Split packed QKV, rotate Q and K and scale Q in one pass."""

import math
from functools import cache

import mlx.core as mx

bf = mx.bfloat16
common = """
    uint i = thread_position_in_grid.x;
    uint lane = i % 32, h = i / 32 % 12, t = i / 384 % L, b = i / (384 * L);
    uint j = ((b * 12 + h) * L + t) * 64 + lane;
    uint z = (b * L + t) * 2304 + h * 64 + lane;
    float theta = float(t) * exp2(-float(lane) / 32.f * base[0]);
    float c = fast::cos(theta), s = fast::sin(theta);
"""
fw = (
    "uint L = x_shape[1];"
    + common
    + """
    float a = x[z], d = x[z + 32], e = x[z + 768], f = x[z + 800];
    volatile bfloat lo = bfloat(a * c - d * s), hi = bfloat(a * s + d * c);
    q[j] = bfloat(float(lo) * 0.125f);
    q[j + 32] = bfloat(float(hi) * 0.125f);
    k[j] = bfloat(e * c - f * s);
    k[j + 32] = bfloat(e * s + f * c);
    v[j] = x[z + 1536];
    v[j + 32] = x[z + 1568];
"""
)
bw = (
    "uint L = q_shape[2];"
    + common
    + """
    float a = float(q[j]) * 0.125f, d = float(q[j + 32]) * 0.125f, e = k[j], f = k[j + 32];
    x[z] = bfloat(d * s + a * c);
    x[z + 32] = bfloat(d * c - a * s);
    x[z + 768] = bfloat(f * s + e * c);
    x[z + 800] = bfloat(f * c - e * s);
    x[z + 1536] = v[j];
    x[z + 1568] = v[j + 32];
"""
)


@cache
def make(theta):
    base = mx.array([math.log2(theta)])
    f = mx.fast.metal_kernel(
        name="qkv_f", input_names=["x", "base"], output_names=["q", "k", "v"], source=fw
    )
    g = mx.fast.metal_kernel(
        name="qkv_b", input_names=["q", "k", "v", "base"], output_names=["x"], source=bw
    )

    def args(x):
        return dict(grid=(x.size // 6, 1, 1), threadgroup=(256, 1, 1))

    @mx.custom_function
    def apply(x):
        if mx.default_device() != mx.gpu:
            raise ValueError("Fused rotary embeddings require the GPU")
        if x.ndim != 3 or x.shape[-1] != 2304 or x.dtype != bf or not x.size:
            raise ValueError("Expected packed BF16 QKV of shape [batch, length, 2304]")
        return tuple(
            f(
                inputs=[x, base],
                output_shapes=[(x.shape[0], 12, x.shape[1], 64)] * 3,
                output_dtypes=[bf] * 3,
                **args(x),
            )
        )

    @apply.vjp
    def back(x, grad, out):
        return g(inputs=[*grad, base], output_shapes=[x.shape], output_dtypes=[bf], **args(x))[0]

    return apply

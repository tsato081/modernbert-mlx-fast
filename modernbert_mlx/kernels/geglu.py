"""First-order BF16 GeGLU for Metal, preserving the intermediate rounding of MLX."""

import math
from functools import cache, partial

import mlx.core as mx
import mlx.nn as nn


@partial(mx.compile, shapeless=True)
def geglu(gate, values):
    return nn.gelu(gate) * values


@cache
def _resources():
    """Index by the actual 16 bits, so the table requires no interpolation or quantization."""
    values = mx.arange(1 << 16).astype(mx.uint16).view(mx.bfloat16)
    normalized = values / math.sqrt(2)
    twice_cdf = 1 + mx.erf(normalized)
    table = mx.stack([twice_cdf, mx.exp(-mx.square(normalized)), values * twice_cdf / 2], axis=-1)
    constants = mx.array([2 / math.sqrt(math.pi), math.sqrt(2)], dtype=mx.bfloat16)
    mx.eval(table, constants)
    kernel = mx.fast.metal_kernel(
        name="packed_geglu_backward",
        input_names=["packed", "upstream", "table", "constants"],
        output_names=["result"],
        source="""
            uint pos = thread_position_in_grid.x;
            uint index = (pos / WIDTH) * (2 * WIDTH) + pos % WIDTH;
            T gate = packed[index];
            T value = packed[index + WIDTH];
            T grad = upstream[pos];
            uint lookup = uint(as_type<ushort>(gate)) * 3;
            T scale = T(value * grad) * T(0.5f);
            T term = T(T(constants[0] * T(gate * scale)) * table[lookup + 1]);
            volatile T direct = T(table[lookup] * scale);
            volatile T chain = T(float(term) / float(constants[1]));
            result[index] = direct + chain;
            result[index + WIDTH] = table[lookup + 2] * grad;
        """,
    )
    return kernel, table, constants


@mx.custom_function
def packed_geglu(projection):
    if projection.dtype != mx.bfloat16 or mx.default_device() != mx.gpu:
        raise ValueError("packed_geglu requires BF16 on Metal")
    return geglu(*mx.split(projection, 2, axis=-1))


@packed_geglu.vjp
def _backward(projection, gradient, output):
    if gradient.dtype != mx.bfloat16:
        raise ValueError("packed_geglu requires a BF16 cotangent")
    kernel, table, constants = _resources()
    return kernel(
        inputs=[projection, gradient, table, constants],
        template=[("T", mx.bfloat16), ("WIDTH", gradient.shape[-1])],
        grid=(gradient.size, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[projection.shape],
        output_dtypes=[projection.dtype],
    )[0]

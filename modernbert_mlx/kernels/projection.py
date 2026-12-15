"""Metal 4 projections selected by the number of padded tokens per batch."""

from functools import cache

import mlx.core as mx

bf = mx.bfloat16


def linear(weights, name, inputs):
    result = inputs @ weights[name + ".weight"].T
    bias = weights.get(name + ".bias")
    return result if bias is None else result + bias


@cache
def mpp_kernel():
    return mx.fast.metal_kernel(
        name="mpp_tune",
        input_names=["a", "b"],
        output_names=["c"],
        header="#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n",
        source="""
    using namespace mpp;
    using namespace mpp::tensor_ops;
    constexpr auto desc = matmul2d_descriptor(M, N, int(dynamic_extent), TA, TB, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto x =
        tensor(const_cast<device bfloat*>(a), dextents<int32_t, 2>(a_shape[1], a_shape[0]));
    auto w =
        tensor(const_cast<device bfloat*>(b), dextents<int32_t, 2>(b_shape[1], b_shape[0]));
    int rows = TA ? a_shape[1] : a_shape[0], cols = TB ? b_shape[0] : b_shape[1];
    auto y = tensor(c, dextents<int32_t, 2>(cols, rows));
    int i = threadgroup_position_in_grid.y * M, j = threadgroup_position_in_grid.x * N;
    auto xt = x.slice(TA ? i : 0, TA ? 0 : i);
    auto wt = w.slice(TB ? 0 : j, TB ? j : 0);
    auto yt = y.slice(j, i);
    op.run(xt, wt, yt);
""",
    )


def mpp(x, w, ta, tb, bm=64, bn=64):
    if x.ndim != 2 or w.ndim != 2 or x.dtype != bf or w.dtype != bf:
        raise ValueError("MPP requires two BF16 matrices")
    a = x.shape[int(ta)]
    b = w.shape[int(not tb)]
    if bm not in (32, 64) or bn not in (32, 64) or not x.size or not w.size:
        raise ValueError("Unsupported MPP tile or empty matrix")
    if b % bn or x.shape[int(not ta)] != w.shape[int(tb)]:
        raise ValueError("MPP requires matching inner dimensions and complete output columns")
    return mpp_kernel()(
        inputs=[x, w],
        template=[("M", bm), ("N", bn), ("TA", ta), ("TB", tb)],
        grid=(b // bn * 128, (a + bm - 1) // bm, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(a, b)],
        output_dtypes=[bf],
    )[0]


def _supported(x, w):
    # The projection sees a flattened (batch * length, features) matrix.
    # Small products and unaligned reductions can round differently in BF16.
    return (
        x.ndim == 3
        and w.ndim == 2
        and x.dtype == w.dtype == bf
        and 1 <= x.shape[1] <= 8192
        and 768 <= x.shape[0] * x.shape[1] <= 32768
        and (x.shape[0] * x.shape[1]) % 16 == 0
        and x.shape[2] == w.shape[1]
        and w.shape in ((768, 768), (2304, 768), (6144, 768), (768, 3072))
    )


@mx.custom_function
def project(x, w):
    if not _supported(x, w):
        raise ValueError("Unsupported ModernBERT projection")
    b, a = w.shape
    t = x.shape[0] * x.shape[1]
    n = 64 if t % 64 == 0 else 32
    return mpp(x.reshape(t, a), w, False, True, n, n).reshape(*x.shape[:2], b)


@project.vjp
def back(inputs, g, out):
    x, w = inputs
    b, a = w.shape
    u = x.reshape(-1, a)
    v = g.reshape(-1, b)
    t = u.shape[0]
    n = 64 if t % 64 == 0 else 32
    dx = mpp(v, w, False, False, n, n).reshape(x.shape)
    # Long reductions in non-square weight gradients favor native MLX.
    native = t >= 6144 and a != b and (b != 6144 or t >= 12288)
    dw = v.T @ u if native else mpp(v, u, True, False, 64, 64)
    return dx, dw


def dispatch(weights, name, x):
    w = weights[name + ".weight"]
    if weights.get(name + ".bias") is None and _supported(x, w):
        return project(x, w)
    return linear(weights, name, x)

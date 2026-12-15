"""Exact windowed embedding update. Map the union of all IDs (including pads)
to a compact array. Omitted rows must have zero gradients. Replay their
updates at the window boundary before exporting weights.
"""

from functools import cache

import mlx.core as mx
import numpy as np


@cache
def kernel():
    return mx.fast.metal_kernel(
        name="merge_idle",
        input_names=["p", "h", "v", "s", "slots", "pa", "ha", "va"],
        output_names=["pw", "hw", "vw"],
        source="""
#pragma clang fp contract(off)
    uint i = thread_position_in_grid.x;
    int j = slots[i / 768];
    if (j >= 0) {
        int k = j * 768 + i % 768;
        pw[i] = pa[k];
        hw[i] = ha[k];
        vw[i] = va[k];
        return;
    }
    float a = p[i], b = h[i], c = v[i];
    for (int n = 0; n < s_shape[0]; n++) {
        b = 0.9f * b;
        c = 0.999f * c;
        a = a * s[3 * n] - s[3 * n + 1] * b / (precise::sqrt(c) * s[3 * n + 2] + 1.e-8f);
    }
    pw[i] = a;
    hw[i] = b;
    vw[i] = c;
""",
    )


def setup(ids, rows):
    if not 1 <= len(ids) <= 32:
        raise ValueError("Expected 1 to 32 batches per window")
    if any(x.dtype.kind not in "iu" or not x.size for x in ids):
        raise ValueError("Expected non-empty integer ID arrays")
    slots = np.full(rows, -1, np.int32)
    use = np.unique(np.concatenate([x.reshape(-1) for x in ids]))
    if use[0] < 0 or use[-1] >= rows:
        raise ValueError("Token ID outside embedding table")
    use = use.astype(np.int32, copy=False)
    slots[use] = np.arange(len(use))
    return mx.array(use), mx.array(slots), [mx.array(slots[x]) for x in ids]


def merge(state, s, slots, active):
    for group in (state, active):
        if len(group) != 3 or group[0].shape[1:] != (768,):
            raise ValueError("Expected 768-wide embedding weights and moments")
        if any(t.shape != group[0].shape or t.dtype != mx.float32 for t in group):
            raise ValueError("Embedding weights and moments must have matching FP32 shapes")
    p = state[0]
    if slots.shape != (p.shape[0],) or slots.dtype != mx.int32:
        raise ValueError("Expected one int32 slot per embedding row")
    if s.shape[1:] != (3,) or s.dtype != mx.float32:
        raise ValueError("Expected three FP32 schedule values per step")
    return kernel()(
        inputs=[*state, s, slots, *active],
        grid=(p.size, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[p.shape] * 3,
        output_dtypes=[mx.float32] * 3,
    )

"""Packed FP32 AdamW state and BF16 compute weights for ModernBERT."""

from functools import cache, partial

import mlx.core as m

from ..adamw import FusedAdamW, adam_kernel
from ..model import EMBEDDING

bf = m.bfloat16


@partial(m.compile, shapeless=True)
def base(p, g, h, v, *s):
    w, a, b = adam_kernel(p, g.astype(m.float32), h, v, *s)
    return w, a, b, w.astype(bf)


def pack(p, h, v):
    return m.stack([x.reshape(-1, 4) for x in (p, h, v)], axis=1)


def unpack(t, shape):
    return [t[:, k, :].reshape(shape) for k in range(3)]


@cache
def kernel():
    return m.fast.metal_kernel(
        name="adam_vec",
        input_names=["x", "g", "s"],
        output_names=["y", "w"],
        source="""
#pragma clang fp contract(off)
    uint pos=thread_position_in_grid.x;
    auto src=(device const float4*)x;
    auto dst=(device float4*)y;
    for(uint t=0;t<N;t++){
        uint i=pos*N+t;
        float4 p=src[i*3],h=src[i*3+1],v=src[i*3+2];
        float4 a=float4(((device const bfloat4*)g)[i]);
        h=0.9f*h+0.1f*a;
        v=0.999f*v+0.001f*(a*a);
        p=p*s[0]-(s[1]*h)/(precise::sqrt(v)*s[2]+1.e-8f);
        dst[i*3]=p;dst[i*3+1]=h;dst[i*3+2]=v;
        ((device bfloat4*)w)[i]=bfloat4(p);
    }
""",
    )


def vec(x, g, s, n=2):
    return kernel()(
        inputs=[x, g, s],
        template=[("N", n)],
        grid=(g.size // (4 * n), 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[x.shape, g.shape],
        output_dtypes=[m.float32, bf],
    )


def eligible(x):
    return x.size >= 768 and x.size % 8 == 0


def init(p):
    return {
        k: pack(x, m.zeros_like(x), m.zeros_like(x)) if k != EMBEDDING and eligible(x) else x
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
                self.schedule = m.stack([1 - a * b, c, d])
            w, self.cache[id(p)] = vec(p, g, self.schedule, 1)
        elif g.dtype == m.float32:
            w = super().apply_single(g, p, state)
            self.cache[id(p)] = w
        else:
            w, state["m"], state["v"], self.cache[id(p)] = base(
                p, g, state["m"], state["v"], *self.scalars
            )
        return w

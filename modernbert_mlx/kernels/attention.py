"""Masked softmax and first-order local attention for 12 heads of width 64."""

from functools import cache

import mlx.core as m

bf = m.bfloat16
MAX_LENGTH = 8192
FUSED_GLOBAL_LIMIT = 1024


_WINDOW = """
// Align the first key in the +/-64 band to a 128-column reduction group.
// Two groups cover every valid key, including both endpoints.
inline uint window_start(uint row) {
    return row >= 64 ? ((row - 64) / 128) * 128 : 0;
}

inline void clear_outside(device bfloat* out, uint lane, uint start, uint length) {
    for (uint i = lane * 4; i < length; i += 128) {
        if (i >= start && i < start + 256) continue;
        for (uint j = 0; j < 4 && i + j < length; j++) out[i + j] = bfloat(0);
    }
}
"""


@cache
def _backward_kernel():
    # MLX 0.32.5 reduces rows up to 512 with one SIMD group, then four
    # groups up to 1024. Longer local rows still span only two groups.
    # Reproduce the BF16 rounding of each partial sum.
    return m.fast.metal_kernel(
        name="masked_softmax_vjp",
        header=_WINDOW,
        input_names=["p", "dy", "valid"],
        output_names=["dx"],
        source="""
            uint row = thread_position_in_grid.x / 32;
            uint lane = thread_position_in_grid.x % 32;
            uint L = p_shape[3];
            uint H = p_shape[1];
            uint M = valid_shape[2];
            uint maskbase = (row / (H * L) * M + row % M) * L;
            uint start = WINDOW ? window_start(row % L) : 0;
            T a[4*N], w[4*N], totals[GROUPS] = {};
            for (uint j = 0; j < 4*N; ++j) {
                uint i = start + lane * 4 + (j / 4) * 128 + j % 4;
                uint index = row * L + i;
                a[j] = i < L ? p[index] : T(0);
                w[j] = i < L ? T(a[j] * dy[index]) : T(0);
                totals[(j / 4) % GROUPS] += w[j];
            }
            T sum = T(simd_sum(float(totals[0])));
            if (GROUPS > 1) {
                float part = lane == 0 ? float(sum) : 0;
                for (uint k = 1; k < GROUPS; ++k) {
                    T subtotal = T(simd_sum(float(totals[k])));
                    if (lane == k) part = float(subtotal);
                }
                sum = T(simd_sum(part));
            }
            for (uint j = 0; j < 4*N; ++j) {
                uint i = start + lane * 4 + (j / 4) * 128 + j % 4;
                // Preserve the BF16 rounding before subtraction.
                volatile T prod = T(a[j] * sum);
                if (i < L) dx[row * L + i] = valid[maskbase + i] ? T(w[j] - prod) : T(0);
            }
            if (WINDOW) clear_outside(dx + row * L, lane, start, L);
        """,
    )


@cache
def kernel():
    return m.fast.metal_kernel(
        name="masked_precise",
        input_names=["x", "mask"],
        output_names=["p"],
        source="""
    uint row=thread_position_in_grid.x/32, lane=thread_position_in_grid.x%32;
    uint L=x_shape[3], H=x_shape[1], M=mask_shape[2];
    uint start=(row/(H*L)*M+row%M)*L;
    float a[4*N], hi=-INFINITY;
    for(uint j=0;j<4*N;++j){
        uint i=lane*4+(j/4)*128+j%4;
        a[j]=i>=L ? -INFINITY : (mask[start+i] ? float(x[row*L+i]) : -0x1.fep127f);
        hi=max(hi,a[j]);
    }
    hi=simd_max(hi);
    float den=0;
    for(uint k=0;k<N;++k){
        float sum=0;
        for(uint j=4*k;j<4*k+4;++j){
            a[j]=fast::exp(a[j]-hi);
            sum+=a[j];
        }
        float part=simd_sum(sum);
        if(lane==k) den=part;
    }
    float inv=1.0f/simd_sum(den);
    for(uint j=0;j<4*N;++j){
        uint i=lane*4+(j/4)*128+j%4;
        if(i<L)p[row*L+i]=bfloat(a[j]*inv);
    }
    """,
    )


def fused(x, mask):
    return kernel()(
        inputs=[x, mask],
        template=[("N", (x.shape[-1] + 127) // 128)],
        grid=(x.size // x.shape[-1] * 32, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[bf],
    )[0]


@cache
def _window_kernel():
    return m.fast.metal_kernel(
        name="win_soft",
        header=_WINDOW,
        input_names=["x", "mask"],
        output_names=["p"],
        source="""
    uint row=thread_position_in_grid.x/32,lane=thread_position_in_grid.x%32;
    uint L=mask_shape[3],r=row%L,off=row*L;
    uint mb=(row/(12*L)*L+r)*L;
    uint start=window_start(r);
    float a[8],hi=-INFINITY;
    for(uint j=0;j<8;j++){
        uint i=start+lane*4+j/4*128+j%4;
        a[j]=i<L && mask[mb+i]?float(x[off+i]):-INFINITY;
        hi=max(hi,a[j]);
    }
    hi=simd_max(hi);
    if(hi==-INFINITY){
        for(uint j=lane;j<L;j+=32)p[off+j]=bfloat(1.f/float(L));
        return;
    }
    float den=0;
    for(uint k=0;k<2;k++){
        // Above 4096 MLX uses online normalization. The two active chunks
        // occupy different SIMD groups, even across the 4096-key boundary.
        float peak=hi;
        if(L>4096){
            peak=-INFINITY;
            for(uint j=k*4;j<k*4+4;j++)peak=max(peak,a[j]);
        }
        float part=0;
        for(uint j=k*4;j<k*4+4;j++){
            if(peak!=-INFINITY)part+=fast::exp(a[j]-peak);
            a[j]=fast::exp(a[j]-hi);
        }
        if(L>4096){
            float group_peak=simd_max(peak);
            if(peak!=-INFINITY)part*=fast::exp(peak-group_peak);
            part=simd_sum(part);
            part*=fast::exp(group_peak-hi);
        }else{
            part=simd_sum(part);
        }
        if(lane==(k+start/128)%32)den=part;
    }
    float inv=1.f/simd_sum(den);
    for(uint j=0;j<8;j++){
        uint i=start+lane*4+j/4*128+j%4;
        if(i<L)p[off+i]=bfloat(a[j]*inv);
    }
    clear_outside(p + off, lane, start, L);
    """,
    )


def fast(mask, *, local):
    """Use a key padding mask intersected with the ±64 band for local attention."""
    batch, _, _, length = mask.shape
    if (
        not batch
        or mask.dtype != m.bool_
        or not 65 <= length <= MAX_LENGTH
        or mask.shape != (batch, 1, length if local else 1, length)
    ):
        raise ValueError("Unsupported attention mask")

    def checked(fn):
        def attend(q, k, v):
            if any(x.shape != (batch, 12, length, 64) or x.dtype != bf for x in (q, k, v)):
                raise ValueError("Expected BF16 attention inputs with 12 heads of width 64")
            return fn(q, k, v)

        return attend

    # Bound the size of each score matrix and the Metal row offsets.
    # Split independent samples so the reduction order stays unchanged.
    chunk = (1 << 30) // (12 * length * length)
    if batch > chunk:
        pieces = [
            (slice(i, i + chunk), fast(mask[i : i + chunk], local=local))
            for i in range(0, batch, chunk)
        ]

        def split(q, k, v):
            return m.concatenate([fn(q[s], k[s], v[s]) for s, fn in pieces])

        return checked(split)
    narrow = local and length > 256

    def args(x):
        return dict(
            grid=(x.size // length * 32, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[x.shape],
            output_dtypes=[bf],
        )

    @m.custom_function
    def soft(x):
        if narrow:
            return _window_kernel()(inputs=[x, mask], **args(x))[0]
        return fused(x, mask)

    @soft.vjp
    def backward(x, g, p):
        chunks = 2 if narrow else (length + 127) // 128
        groups = 1 if length <= 512 else min(chunks, 4)
        template = [("T", bf), ("N", chunks), ("GROUPS", groups), ("WINDOW", narrow)]
        return _backward_kernel()(inputs=[p, g, mask], template=template, **args(p))[0]

    if not local and length > FUSED_GLOBAL_LIMIT:

        def dense(q, k, v):
            scores = q @ k.swapaxes(-1, -2)
            masked = m.where(mask, scores, m.finfo(bf).min)
            return m.softmax(masked, axis=-1, precise=True) @ v

        return checked(dense)

    if not local or length <= 128:
        return checked(lambda q, k, v: soft(q @ k.swapaxes(-1, -2)) @ v)
    i = m.arange((length + 63) // 64)
    band = m.abs(i[:, None] - i[None, :]) <= 1
    # Fully masked rows attend uniformly. Only their query blocks need all values.
    empty = ~m.any(mask, axis=-1)
    if length % 64:
        empty = m.pad(empty, [(0, 0), (0, 0), (0, 64 - length % 64)])
    vb = band | empty.reshape(batch, 1, -1, 64).any(axis=-1, keepdims=True)
    mm = m.block_masked_mm

    def tr(x):
        return x.swapaxes(-1, -2)

    @m.custom_function
    def qk(q, k):
        return mm(q, tr(k), block_size=64, mask_out=band)

    @qk.vjp
    def dqk(inputs, ds, out):
        q, k = inputs
        return mm(ds, k, block_size=64, mask_lhs=band), mm(tr(ds), q, block_size=64, mask_lhs=band)

    @m.custom_function
    def pv(p, v):
        return mm(p, v, block_size=64, mask_lhs=vb)

    @pv.vjp
    def dpv(inputs, do, out):
        p, v = inputs
        return mm(do, tr(v), block_size=64, mask_out=vb), mm(
            tr(p), do, block_size=64, mask_lhs=tr(vb)
        )

    return checked(lambda q, k, v: pv(soft(qk(q, k)), v))

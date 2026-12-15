"""Local self-attention for ModernBERT training."""

import platform

import mlx.core as mx

from .kernels.attention import MAX_LENGTH, fast


def supported_device():
    return (
        platform.mac_ver()[0].split(".")[0] == "26"
        and mx.__version__ in {"0.32.2", "0.32.5"}
        and mx.default_device() == mx.gpu
        and mx.device_info().get("device_name") == "Apple M3 Ultra"
    )


def local_attention(q, k, v, attention_mask, *, engine="auto"):
    """Attend to valid keys within ±64 positions, with first-order gradients.

    Q, K and V are BF16 [batch, 12, length, 64]. Apply RoPE before calling
    and leave Q unscaled. The Boolean [batch, length] mask marks valid keys.
    Fully masked rows attend uniformly, matching finite-minimum masking.
    """
    if engine not in ("auto", "dense", "metal"):
        raise ValueError("engine must be 'auto', 'dense' or 'metal'")
    if (
        q.ndim != 4
        or q.shape[1] != 12
        or q.shape[3] != 64
        or k.shape != q.shape
        or v.shape != q.shape
    ):
        raise ValueError("Expected matching Q, K and V of shape [batch, 12, length, 64]")
    if any(x.dtype != mx.bfloat16 for x in (q, k, v)):
        raise TypeError("Q, K and V must be BF16")
    batch, _, length, _ = q.shape
    if not batch or not 1 <= length <= MAX_LENGTH:
        raise ValueError("Expected a non-empty batch and length 1..8192")
    if attention_mask.shape != (batch, length) or attention_mask.dtype != mx.bool_:
        raise ValueError("Expected a Boolean [batch, length] key mask")

    positions = mx.arange(length)
    band = mx.abs(positions[:, None] - positions[None, :]) <= 64
    valid = attention_mask[:, None, None, :] & band
    scaled = q * 0.125
    if engine == "metal":
        if length <= 64 or mx.default_device() != mx.gpu or not mx.metal.is_available():
            raise ValueError("Metal requires an MLX Metal GPU and length 65..8192")
    if engine == "metal" or (engine == "auto" and length > 64 and supported_device()):
        return fast(valid, local=True)(scaled, k, v)
    scores = scaled @ k.swapaxes(-1, -2)
    masked = mx.where(valid, scores, mx.finfo(scores.dtype).min)
    return mx.softmax(masked, axis=-1, precise=True) @ v

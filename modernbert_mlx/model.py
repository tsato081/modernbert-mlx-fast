"""ModernBERT encoder shared by the standard and optimized MLX trainers."""

from operator import getitem

import mlx.core as mx
import mlx.nn as nn

from .kernels.attention import MAX_LENGTH, fast as training_attention
from .kernels.geglu import packed_geglu
from .kernels.projection import dispatch, linear
from .kernels.rotary import make

EMBEDDING = "encoder.embeddings.tok_embeddings.weight"


def compute_weights(weights):
    """Cast only the selected embedding rows during the forward pass."""
    return {k: v if k == EMBEDDING else v.astype(mx.bfloat16) for k, v in weights.items()}


def encode(
    weights,
    config,
    ids,
    mask,
    *,
    cls_only=False,
    metal_geglu=False,
    metal_attention=False,
    checkpoint_attention=False,
    use_mpp=False,
    lookup=getitem,
):
    """Return first-token representations. Standard MLX is the default."""
    project = dispatch if use_mpp else linear

    def norm(name, inputs):
        return mx.fast.layer_norm(inputs, weights[name + ".weight"], None, config.norm_eps)

    batch, length = ids.shape
    heads = config.num_attention_heads
    width = config.hidden_size // heads
    positions = mx.arange(length)
    valid = mask[:, None, None, :].astype(mx.bool_)
    local = mx.abs(positions[:, None] - positions[None, :]) <= config.sliding_window
    masks = {"full_attention": valid, "sliding_attention": valid & local}
    training = {}
    if (
        metal_attention
        and heads == 12
        and width == config.sliding_window == 64
        and 64 < length <= MAX_LENGTH
        and weights["encoder.embeddings.norm.weight"].dtype == mx.bfloat16
        and mx.default_device() == mx.gpu
    ):
        for kind, layer_mask in masks.items():
            attend = training_attention(layer_mask, local=kind == "sliding_attention")
            training[kind] = mx.checkpoint(attend) if checkpoint_attention else attend
    tokens = lookup(weights[EMBEDDING], ids).astype(weights["encoder.embeddings.norm.weight"].dtype)
    hidden = norm("encoder.embeddings.norm", tokens)
    for index, kind in enumerate(config.layer_types):
        prefix = f"encoder.layers.{index}."
        inputs = norm(prefix + "attn_norm", hidden) if index else hidden
        qkv = project(weights, prefix + "attn.Wqkv", inputs)
        theta = config.rope_parameters[kind]["rope_theta"]
        # Keep the final layer on the same SDPA path for full and CLS-only queries.
        if kind in training and index != len(config.layer_types) - 1:
            query, key, value = make(theta)(qkv)
            attended = training[kind](query, key, value)
        else:
            query, key, value = qkv.reshape(batch, length, 3, heads, width).transpose(2, 0, 3, 1, 4)
            attention_mask = masks[kind]
            if cls_only and index == len(config.layer_types) - 1:
                query = query[:, :, :1]
                hidden = hidden[:, :1]
                attention_mask = attention_mask[:, :, :1]
            query, key = [
                mx.fast.rope(tensor, width, traditional=False, base=theta, scale=1.0, offset=0)
                for tensor in (query, key)
            ]
            attended = mx.fast.scaled_dot_product_attention(
                query, key, value, scale=width**-0.5, mask=attention_mask
            )
        merged = attended.transpose(0, 2, 1, 3).reshape(batch, hidden.shape[1], -1)
        hidden = hidden + project(weights, prefix + "attn.Wo", merged)
        projected = project(weights, prefix + "mlp.Wi", norm(prefix + "mlp_norm", hidden))
        if metal_geglu:
            activation = packed_geglu(projected)
        else:
            gate, values = mx.split(projected, 2, axis=-1)
            activation = nn.gelu(gate) * values
        hidden = hidden + project(weights, prefix + "mlp.Wo", activation)
    return norm("encoder.final_norm", hidden[:, 0])

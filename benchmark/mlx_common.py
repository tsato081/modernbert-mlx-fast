"""MLX adapter for the pinned ModernBERT checkpoint."""

import json
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from modernbert_mlx.model import compute_weights, encode


def load(cache, head):
    if not mx.metal.is_available():
        raise RuntimeError("MLX Metal is unavailable")
    mx.set_default_device(mx.gpu)
    cfg = SimpleNamespace(**json.loads((cache / "config.json").read_text()))
    cfg.sliding_window = cfg.local_attention // 2
    cfg.layer_types = [
        "full_attention" if i % cfg.global_attn_every_n_layers == 0 else "sliding_attention"
        for i in range(cfg.num_hidden_layers)
    ]
    cfg.rope_parameters = {
        "full_attention": {"rope_theta": cfg.global_rope_theta},
        "sliding_attention": {"rope_theta": cfg.local_rope_theta},
    }
    weights = mx.load(str(cache / "model.safetensors"))
    params = {"encoder." + k[6:]: v for k, v in weights.items() if k.startswith("model.")}
    params["classifier"] = mx.array(head)
    mx.eval(params)
    return cfg, params


def objective(encoder):
    def loss(weights, ids, mask, labels):
        hidden = encoder(weights, ids, mask)
        logits = (hidden @ weights["classifier"].T).astype(mx.float32)
        return nn.losses.cross_entropy(logits, labels, reduction="mean")

    return mx.value_and_grad(loss)


def evaluate(weights, cfg, ids, mask):
    # Use the same inference path for both MLX trainers.
    compute = compute_weights(weights)
    hidden = encode(compute, cfg, mx.array(ids), mx.array(mask))
    return np.array((hidden @ compute["classifier"].T).astype(mx.float32))


def ordered_lookup(table, ids):
    """Sum repeated token gradients in input order, with one write per ID."""

    @mx.custom_function
    def gather(w):
        return w[ids]

    @gather.vjp
    def backward(w, dy, out):
        flat = np.asarray(ids).ravel()
        rows, counts = np.unique(flat, return_counts=True)
        order = np.argsort(flat, kind="stable")
        starts = counts.cumsum() - counts
        grad = mx.zeros_like(w)
        values = dy.reshape(-1, w.shape[1])
        # Rows of equal frequency share a rectangular reduction. Remapping
        # IDs in the fast trainer preserves each row's order and frequency.
        for n in np.unique(counts):
            group = counts == n
            index = order[starts[group, None] + np.arange(n)]
            grad[mx.array(rows[group])] = values[mx.array(index.astype(np.int32))].sum(axis=1)
        return grad

    return gather(table)

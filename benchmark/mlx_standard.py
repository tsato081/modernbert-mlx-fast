"""MLX standard operations and AdamW."""

from operator import getitem

import mlx.core as mx
import mlx.optimizers as optim

from modernbert_mlx.model import compute_weights, encode

from .common import run
from .mlx_common import evaluate, load, objective, ordered_lookup


def setup(cache, head, *, cls_only=False, native_lookup=False):
    cfg, params = load(cache, head)
    lookup = getitem if native_lookup else ordered_lookup
    opt = optim.AdamW(learning_rate=1e-5, weight_decay=0.01, bias_correction=True)

    def encoder(weights, ids, mask):
        return encode(weights, cfg, ids, mask, cls_only=cls_only, lookup=lookup)

    step = objective(encoder)

    def train_epoch(batches):
        nonlocal params
        for ids, mask, labels in batches:
            compute = compute_weights(params)
            loss, grads = step(compute, mx.array(ids), mx.array(mask), mx.array(labels))
            grads = {k: v.astype(mx.float32) for k, v in grads.items()}
            params = opt.apply_gradients(grads, params)
            mx.eval(loss, params, opt.state)
        return loss.item()

    def predict(ids, mask):
        return evaluate(params, cfg, ids, mask)

    return train_epoch, predict, lambda: params


if __name__ == "__main__":
    run("mlx_standard", setup)

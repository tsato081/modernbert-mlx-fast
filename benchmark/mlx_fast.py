"""MLX with custom training kernels and windowed AdamW."""

from itertools import islice
from types import SimpleNamespace

import mlx.core as mx

from modernbert_mlx.kernels.projection import project
from modernbert_mlx.kernels.updates import Updates
from modernbert_mlx.model import encode

from .common import run
from .mlx_common import evaluate, load, objective, ordered_lookup


def setup(cache, head, *, cls_only=False, checkpoint_attention=False):
    cfg, params = load(cache, head)
    settings = SimpleNamespace(learning_rate=1e-5, weight_decay=0.01)
    # Metal Performance Primitives are optional on older Metal devices.
    try:
        x = mx.ones((16, 128, 768), mx.bfloat16)
        w = mx.ones((768, 768), mx.bfloat16)
        use_mpp = mx.all(project(x, w) == 768).item()
    except (RuntimeError, ValueError):
        use_mpp = False
    print("MPP available:", use_mpp, flush=True)
    updates = None
    exported = None

    def encoder(weights, ids, mask):
        return encode(
            weights,
            cfg,
            ids,
            mask,
            cls_only=cls_only,
            lookup=ordered_lookup,
            metal_geglu=True,
            metal_attention=True,
            checkpoint_attention=checkpoint_attention,
            use_mpp=use_mpp,
        )

    step = objective(encoder)

    def train_epoch(batches):
        nonlocal updates, params
        if updates is None:
            updates = Updates(params, settings, cfg)
            params = None
        while window := list(islice(batches, 32)):
            local = updates.begin_ids([ids for ids, _, _ in window])
            for ids, (_, mask, labels) in zip(local, window, strict=True):
                loss, grads = step(updates.compute, ids, mx.array(mask), mx.array(labels))
                mx.eval(loss, updates.update(grads, settings.learning_rate))
        return loss.item()

    def predict(ids, mask):
        nonlocal exported
        if exported is None:
            exported = updates.weights()
        return evaluate(exported, cfg, ids, mask)

    return train_epoch, predict, lambda: updates.weights()


if __name__ == "__main__":
    run("mlx_fast", setup)

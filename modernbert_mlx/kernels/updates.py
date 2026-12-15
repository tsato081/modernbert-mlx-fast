"""Windowed optimizer state for the MLX trainer."""

import mlx.core as mx

from ..model import EMBEDDING, compute_weights
from .optimizer import Vector, init
from .window import merge, setup


class Updates:
    """Hold packed state across epochs and materialize standard weights for export."""

    def __init__(self, params, cfg, config):
        if (
            config.hidden_size,
            config.num_attention_heads,
            config.intermediate_size,
            config.sliding_window,
        ) != (768, 12, 3072, 64):
            raise ValueError("Unsupported encoder dimensions")
        # Three-dimensional arrays are reserved for packed (weight, m, v) state.
        if any(p.ndim > 2 or p.dtype != mx.float32 for p in params.values()):
            raise ValueError("Expected FP32 master parameters of rank at most two")
        if len({id(p) for p in params.values()}) != len(params):
            raise ValueError("Tied parameters are unsupported")
        embedding = params[EMBEDDING]
        if embedding.ndim != 2 or embedding.shape[1] != 768:
            raise ValueError("Expected a 768-wide FP32 embedding table")
        self.shapes = {k: v.shape for k, v in params.items()}
        self.compute = compute_weights(params)
        self.params = init(params)
        self.opt = Vector(
            learning_rate=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
            bias_correction=True,
        )
        self.opt.init(self.compute)
        self.pending = None
        mx.eval(self.params, self.compute, self.opt.state)

    def begin_ids(self, ids):
        if self.pending is not None:
            raise RuntimeError("Embedding window not closed")
        state = self.opt.state[EMBEDDING]
        frozen = [self.params[EMBEDDING], state["m"], state["v"]]
        use, slots, local = setup(ids, frozen[0].shape[0])
        self.compute[EMBEDDING] = self.params[EMBEDDING] = frozen[0][use]
        state["m"] = frozen[1][use]
        state["v"] = frozen[2][use]
        self.pending = (frozen, slots, [], len(ids))
        return local

    def update(self, gradients, rate):
        if self.pending is None:
            raise RuntimeError("Call begin_ids before updating weights")
        self.opt.learning_rate = rate
        self.params, self.compute = self.opt.apply_gradients(gradients, self.params)
        frozen, slots, schedules, count = self.pending
        r, d, c, s = self.opt.scalars
        schedules.append(mx.stack([1 - r * d, c, s]))
        if len(schedules) == count:
            state = self.opt.state[EMBEDDING]
            full = merge(
                frozen,
                mx.stack(schedules),
                slots,
                [self.params[EMBEDDING], state["m"], state["v"]],
            )
            self.params[EMBEDDING], state["m"], state["v"] = full
            self.compute[EMBEDDING] = full[0]
            self.pending = None
        return self.params, self.compute, self.opt.state

    def weights(self):
        if self.pending is not None:
            raise RuntimeError("Cannot save an incomplete window")
        return {
            k: mx.contiguous(v[:, 0, :].reshape(self.shapes[k])) if v.ndim == 3 else v
            for k, v in self.params.items()
        }

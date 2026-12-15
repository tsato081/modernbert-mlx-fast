from functools import partial

import mlx.core as mx
import mlx.optimizers as optim


@partial(mx.compile, shapeless=True)
def adam_kernel(param, grad, mean, variance, rate, decay, correction, scale):
    mean = 0.9 * mean + 0.1 * grad
    variance = 0.999 * variance + 0.001 * mx.square(grad)
    update = correction * mean / (mx.sqrt(variance) * scale + 1e-8)
    return param * (1 - rate * decay) - update, mean, variance


class FusedAdamW(optim.AdamW):
    """Fuse per-parameter elementwise operations without specializing on the sequence length."""

    def __init__(
        self, learning_rate, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, bias_correction=True
    ):
        if tuple(betas) != (0.9, 0.999) or eps != 1e-8 or not bias_correction:
            raise ValueError(
                "Fused AdamW requires betas=(0.9, 0.999), eps=1e-8 and bias correction"
            )
        super().__init__(learning_rate, list(betas), eps, weight_decay, bias_correction)

    def apply_gradients(self, gradients, parameters):
        step = self.step + 1
        rate = self.learning_rate
        self.scalars = (
            rate,
            mx.array(self.weight_decay),
            rate / (1 - 0.9**step),
            mx.rsqrt(1 - 0.999**step),
        )
        return super().apply_gradients(gradients, parameters)

    def apply_single(self, gradient, parameter, state):
        updated, state["m"], state["v"] = adam_kernel(
            parameter,
            gradient,
            state["m"],
            state["v"],
            *self.scalars,
        )
        return updated

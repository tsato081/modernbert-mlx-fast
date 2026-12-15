"""Compare local BF16 attention and first-order gradients on synthetic inputs."""

import argparse
import platform
import statistics
import time

import mlx.core as mx

from modernbert_mlx.attention import supported_device
from modernbert_mlx.kernels.attention import MAX_LENGTH, fast

from .common import default_batch_size


def case(batch, length, padding, *, local=True):
    positions = mx.arange(length)
    valid = positions < length - mx.array(padding).reshape(-1, 1, 1, 1)
    mask = mx.broadcast_to(valid, (batch, 1, 1, length))
    if local:
        mask = mask & (mx.abs(positions[:, None] - positions[None, :]) <= 64)
    shape = (batch, 12, length, 64)
    q, k, v, dy = [mx.random.normal(shape, dtype=mx.bfloat16) for _ in range(4)]
    q = q * 0.125  # The fused rotary kernel normally supplies scaled queries.

    def dense(q, k, v):
        scores = q @ k.swapaxes(-1, -2)
        masked = mx.where(mask, scores, mx.finfo(scores.dtype).min)
        return mx.softmax(masked, axis=-1, precise=True) @ v

    def sdpa(q, k, v):
        # Q was already scaled by the fused rotary operation.
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0, mask=mask)

    def run(fn):
        outputs, grads = mx.vjp(fn, [q, k, v], [dy])
        mx.eval(outputs, grads)
        return [*outputs, *grads]

    mx.eval(q, k, v, dy, mask)
    return run, {"dense": dense, "sdpa": sdpa, "optimized": fast(mask, local=local)}


def check(run, methods):
    expected = run(methods["dense"])
    for method in ("sdpa", "optimized"):
        actual = run(methods[method])
        for name, a, b in zip(("output", "dq", "dk", "dv"), expected, actual, strict=True):
            if not mx.array_equal(a, b).item():
                diff = mx.abs(a.astype(mx.float32) - b.astype(mx.float32))
                raise AssertionError(
                    f"{method} {name} {a.shape}: max absolute error {mx.max(diff).item()}"
                )


def measure(run, methods, repeats, tokens):
    samples = {key: [] for key in methods}
    for fn in methods.values():
        for _ in range(3):
            run(fn)
    keys = list(methods)
    for _ in range(repeats):
        for key in keys:
            start = time.perf_counter()
            run(methods[key])
            samples[key].append(time.perf_counter() - start)
        keys = keys[1:] + keys[:1]
    for key, times in samples.items():
        median = statistics.median(times)
        mad = statistics.median(abs(t - median) for t in times)
        print(
            f"{key}: {median*1000:.3f} ms (MAD {mad*1000:.3f}), "
            f"{tokens/median:,.0f} non-padding tokens/s"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--batch", type=int, help="Default 16 through 1024 tokens, smaller for longer sequences"
    )
    parser.add_argument("--length", type=int, default=384)
    parser.add_argument("--padding", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.batch is None:
        args.batch = default_batch_size(args.length)
    if not (
        1 <= args.batch <= 32
        and 65 <= args.length <= MAX_LENGTH
        and 0 <= args.padding < args.length
        and args.repeats > 0
    ):
        parser.error("require batch 1..32, length 65..8192, 0 <= padding < length, repeats > 0")
    if not mx.metal.is_available():
        parser.error("requires the MLX Metal backend")
    mx.set_default_device(mx.gpu)
    print(mx.device_info()["device_name"], "macOS", platform.mac_ver()[0], "MLX", mx.__version__)
    print("local_attention(auto):", "metal" if supported_device() else "dense")
    mx.random.seed(42)
    for length in (65, 127, 128, 129, 255, 256, 257, 383, 384, 385, 511, 512, 513, 768, 1023, 1024):
        for padding in sorted({0, 1, 65, length}):
            check(*case(1, length, padding))
        check(*case(2, length, [1, length], local=False))
    check(*case(3, 1024, [0, 80, 1024]))
    # Keep the default check small. Test longer reduction boundaries on request.
    for length in (1025, 2048, 4096, 4097, 8192):
        if length <= args.length:
            check(*case(1, length, length // 2))
            check(*case(1, length, 32, local=False))
    print(vars(args))
    run, methods = case(args.batch, args.length, args.padding)
    check(run, methods)
    print("Output and dQ, dK, dV match exactly")
    if not args.check_only:
        measure(run, methods, args.repeats, args.batch * (args.length - args.padding))


if __name__ == "__main__":
    main()

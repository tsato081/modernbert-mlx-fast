# Equivalence proofs

Lean 4 checks two optimizations over the real numbers. To reproduce with
[elan](https://github.com/leanprover/elan) installed, run from this directory:

```sh
lake exe cache get Mathlib.Analysis.Real.Sqrt Mathlib.Analysis.Complex.Exponential
lake build
```

[The build](ModernBERT.lean) checks the main results for dependencies on
axioms beyond Lean’s standard `propext`, `Classical.choice` and `Quot.sound`.

## [Windowed AdamW](ModernBERT/AdamW.lean)

`window_eq_dense` proves that every weight and both moments match dense
AdamW at the end of a window of any length. Both algorithms receive the same
gradients and step schedule. Every row outside the active set must have zero
gradient throughout the window.

The [merge kernel](../modernbert_mlx/kernels/window.py) replays the schedule
for idle rows in order. Even with zero gradient, momentum and weight decay
can still move a weight. The proof works column by column and allows
nonzero initial moments.

## [Local attention](ModernBERT/LocalAttention.lean)

For any nonempty sequence, key mask and head inputs, `forward_eq` proves
that skipping blocks preserves the output. For any incoming gradient,
`backward_eq` proves that the [optimized backward pass](../modernbert_mlx/kernels/attention.py)
matches the dense softmax and matrix-product gradient formulas for scaled
Q, K and V. It takes those formulas as given.

- Every valid key within ±64 positions falls inside both the retained
  64×64 blocks and the two aligned 128-column chunks.
- A fully masked row attends uniformly to **all** values. Its score
  gradient is zero, but its contribution to the V gradient is preserved.
- `shift_eq` and `rebase` justify subtracting a row maximum and rescaling
  partial exponential sums to a common maximum.

## Scope

The proofs model masked positions as having exactly zero probability when
any key is valid. A finite mask sentinel alone does not imply this over the
reals. The model excludes floating-point rounding, underflow, NaNs and
valid scores at the mask floor.

Lean checks the formulas written here. It does not execute or verify Python,
Metal, MLX or PyTorch, or establish end-to-end training equivalence.
See the [numerical tests](../tests/) and [benchmarks](../benchmark/README.md)
for implementation checks.

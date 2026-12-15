# Faster ModernBERT fine-tuning on Apple Silicon

MLX and Metal kernels for [SB Intuitions’ ModernBERT-ja-310M](https://huggingface.co/sbintuitions/modernbert-ja-310m).

On an M3 Ultra, the optimized MLX trainer fine-tuned ModernBERT **1.39–1.61×
faster than the MLX reference** and **1.63–1.67× faster than PyTorch MPS**
on JNLI and livedoor.

## Why it's faster

The [optimized trainer](benchmark/mlx_fast.py) reduces how much data the GPU
moves and how much work it does per step.

- **Attention.** A Metal kernel splits Q, K and V and applies rotary embeddings
  in one pass. Local layers skip whole blocks outside the ±64-token window
  when the sequence is longer than 128 tokens.
- **Feed-forward layers.** The GeGLU backward pass looks up precomputed BF16
  values instead of recomputing them for every token.
- **Linear projections.** The trainer uses Metal Performance Primitives for
  selected matrix shapes based on batch size and sequence length.
- **AdamW.** The optimizer packs weights and moments together. For up to 32
  batches at a time, it updates only the embedding rows those batches use,
  then applies the deferred updates to the remaining rows in one pass.

[Lean proofs](proofs/README.md) show that windowed AdamW and local attention
(forward and backward) match their dense formulas in exact real arithmetic.

## Training time

| Task | Tokens | PyTorch MPS | MLX reference | Optimized MLX |
| --- | ---: | ---: | ---: | ---: |
| JNLI | 128 | 16.59 s | 15.92 s | **9.91 s** |
| livedoor | 384 | 44.96 s | 38.41 s | **27.64 s** |

The optimized trainer matched the MLX reference **byte for byte** on final
weights and validation logits. [Validation accuracy](benchmark/README.md#training-time-on-an-m3-ultra)
was similar across all three trainers.

MLX 0.32.5, 1,024 training examples per task, batch 16, one epoch, seed 42.
Each trainer ran once. Both MLX trainers sum repeated token gradients in
a fixed order. See the [default MLX lookup comparison](benchmark/README.md#default-mlx-lookup).

In an earlier [full-corpus run](benchmark/README.md#full-corpus-accuracy),
optimized MLX trained on all 5,895 livedoor articles in **296 s** versus
**419 s** for the MLX reference (**1.42×**).

## Usage

Run these commands from the repository root on an Apple Silicon Mac with
BF16 support and [uv](https://docs.astral.sh/uv/) installed.

### Try the full training loop

```sh
uv venv --python 3.11
source .venv/bin/activate
uv pip install '.[benchmark]'
python -m benchmark.mlx_fast jnli --train-size 1024
```

The first run downloads the model and dataset. The script fine-tunes for
one epoch and prints training time and validation accuracy. It saves no
trained weights. See the [benchmark guide](benchmark/README.md) to compare
trainers, change the sequence length or reduce memory use.

### Use local attention in your own model

For the standalone kernel, install with `uv pip install .` in your MLX
environment. Call `local_attention` after rotary embeddings and before
merging heads. Leave global layers unchanged.

```python
from modernbert_mlx import local_attention

# q, k, v: BF16 [batch, 12, length, 64], with unscaled q
# attention_mask: Boolean [batch, length], True for valid keys
out = local_attention(q, k, v, attention_mask)
```

The kernel scales queries by 1/8 and attends up to 64 positions in each
direction. It supports first-order gradients and lengths 1–8,192.
Score matrices still use quadratic memory.

On an M3 Ultra with macOS 26, lengths 65–8,192 use Metal automatically.
Other configurations default to dense MLX. Use `engine="metal"` to try
the kernel on another Metal GPU or `engine="dense"` for the reference path.

<details>
<summary>Verify locally without downloading a model or dataset</summary>

```sh
python -m unittest discover -s tests
python -m benchmark.attention --check-only
```

The tests compare outputs and gradients for attention, RoPE, GeGLU and
supported Metal projections. They also cover batch splitting, bucketing,
CLS-only training, repeated token IDs and AdamW weights and moments.
The attention check prints the engine selected by `auto`.

For a memory-intensive check of long sequences and batch splitting, run

```sh
python -m benchmark.attention --check-only --length 8192 --batch 2
```

</details>

## License and attribution

The original code in this repository, including the Metal kernels and
benchmark scripts, is available under the [MIT License](LICENSE).

The benchmarks download the Japanese checkpoint and datasets from their
providers. Model weights and dataset files are distributed separately under
their own terms.

| Resource | Source | License |
| --- | --- | --- |
| [ModernBERT](https://arxiv.org/abs/2412.13663) reference implementation | [Answer.AI and LightOn](https://github.com/AnswerDotAI/ModernBERT) | [Apache-2.0](https://github.com/AnswerDotAI/ModernBERT/blob/main/LICENSE) |
| ModernBERT-ja-310M checkpoint and tokenizer | [SB Intuitions](https://huggingface.co/sbintuitions/modernbert-ja-310m) | [MIT](https://huggingface.co/sbintuitions/modernbert-ja-310m/blob/77675fc96a7e445e982e2ba90246b816efc74ec6/LICENSE) |
| [JGLUE JNLI v1.3](https://github.com/yahoojapan/JGLUE/blob/6f071c09316baae89c3d083a90985b4b1cb9968c/README.md#jnli) | Yahoo Japan Corporation and Waseda University | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| [YJ Captions](https://github.com/yahoojapan/YJCaptions#license), a source of JNLI sentences | Yahoo Japan Corporation | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| livedoor News Corpus articles | [Rondhuit](https://www.rondhuit.com/download.html#ldcc) and the credited publishers | [CC BY-ND 2.1 Japan](https://creativecommons.org/licenses/by-nd/2.1/jp/) |

<details>
<summary>Redistribution and software dependencies</summary>

- When redistributing the Japanese checkpoint, retain the SB Intuitions
  copyright and MIT permission notice.
- When sharing JNLI data, credit the source, link the license and indicate
  changes. Share adaptations under the same or a compatible license.
- The livedoor archive lists the required credits in each section's
  `LICENSE.txt`. Its license permits sharing unchanged articles with
  attribution. It does not grant permission to redistribute edited articles.

The package uses [MLX and mlx-metal](https://github.com/ml-explore/mlx/blob/v0.32.5/LICENSE)
(MIT) and [NumPy](https://github.com/numpy/numpy/blob/v2.4.2/LICENSE.txt)
(BSD-3-Clause). The benchmarks also use
[PyTorch](https://github.com/pytorch/pytorch/blob/v2.8.0/LICENSE) (BSD-3-Clause),
[Transformers](https://github.com/huggingface/transformers/blob/v4.53.3/LICENSE)
and [Tokenizers](https://github.com/huggingface/tokenizers/blob/v0.21.4/LICENSE)
(Apache-2.0). See each distribution for bundled third-party notices.
The build backend is [uv_build](https://pypi.org/project/uv-build/0.11.2/)
(MIT or Apache-2.0).

</details>

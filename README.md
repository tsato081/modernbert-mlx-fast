# Faster ModernBERT fine-tuning on Apple Silicon

MLX and Metal kernels for [SB Intuitions’ ModernBERT-ja-310M](https://huggingface.co/sbintuitions/modernbert-ja-310m).

On an M3 Ultra, we fine-tuned ModernBERT on all 5,895 livedoor training
articles **1.42× faster** than our MLX reference. Training took 4 min 56 s
instead of 6 min 59 s. Both runs reached **97.89% validation accuracy** and
produced byte-identical final weights and validation logits.

[Run the benchmarks](benchmark/README.md) · [Read the training loop](benchmark/mlx_fast.py) · [Use local attention](#use-local-attention-in-your-own-model)

## Training time

| Dataset | Training examples | Tokens | MLX reference | Optimized MLX | Speedup | Accuracy (both) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| JNLI | 1,024 | 128 | 16.00 s | **10.66 s** | 1.50× | 84.06% |
| livedoor | 1,024 | 384 | 38.40 s | **27.70 s** | 1.39× | 88.79% |
| livedoor | 5,895 | Variable | 419.00 s | **295.84 s** | 1.42× | 97.89% |

MLX 0.32.5, batch 16, one epoch, seed 42, one run per trainer. The full
livedoor run grouped articles by length and kept every token. Speedup
varies with sequence length, batch size and padding.

These times cover the full training loop, including attention, rotary
embeddings, GeGLU, projections and AdamW. Both trainers sum repeated
token gradients in a fixed order. See the [comparison with PyTorch MPS](benchmark/README.md#training-time-on-an-m3-ultra)
and [measurement details](benchmark/README.md#measurement-details).

## Use local attention in your own model

From the repository root, install with [uv](https://docs.astral.sh/uv/) on
an Apple Silicon Mac with BF16 support.

```sh
uv venv --python 3.11
uv pip install .
```

Call `local_attention` after rotary embeddings and before merging heads.
Leave global layers unchanged. This applies only the local attention
optimization. The benchmark also uses the other training kernels.

```python
from modernbert_mlx import local_attention

# q, k, v: BF16 [batch, 12, length, 64], with unscaled q
# attention_mask: Boolean [batch, length], True for valid keys
out = local_attention(q, k, v, attention_mask)
```

The function scales queries by 1/8 and attends up to 64 positions in each
direction. It supports lengths 1–8,192 and first-order gradients.
The score matrix still uses quadratic memory. For long training runs,
see [batch sizes and attention checkpointing](benchmark/README.md#long-sequences).

On an M3 Ultra with macOS 26, lengths 65–8,192 use Metal automatically.
Other configurations default to dense MLX. Use `engine="metal"` to try the
kernel on another Metal GPU or `engine="dense"` to force the reference path.

## Verify locally

Run the tests from the repository root after installation. No model or
dataset is required.

```sh
.venv/bin/python -m unittest discover -s tests
.venv/bin/python -m benchmark.attention --check-only
```

The tests cover attention outputs and gradients, repeated token IDs,
projection routing and AdamW weights and moments. Remove `--check-only`
to time the [attention kernel](modernbert_mlx/kernels/attention.py).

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

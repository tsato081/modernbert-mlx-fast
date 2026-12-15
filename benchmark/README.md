# Benchmark ModernBERT fine-tuning on a Mac

Compare **training time and validation accuracy** across [PyTorch MPS](mps.py),
[the MLX reference](mlx_standard.py) and [optimized MLX](mlx_fast.py).

## Run the benchmark

Run from the repository root with [uv](https://docs.astral.sh/uv/) on an Apple Silicon Mac with BF16 support.
The first run downloads [ModernBERT-ja-310M](https://huggingface.co/sbintuitions/modernbert-ja-310m)
(1.26 GB) and the dataset. Later runs reuse the cache.
See [licenses and attribution](../README.md#license-and-attribution) for the model and data terms.

```sh
uv venv --python 3.11 .venv-benchmark
source .venv-benchmark/bin/activate
uv pip install '.[benchmark]'

for task in jnli livedoor; do
  for engine in mps mlx_standard mlx_fast; do
    python -m benchmark.$engine "$task" --train-size 1024
  done
done
```

## Training time on an M3 Ultra

MLX 0.32.5, one run per backend and task, 1,024 examples, one epoch, batch 16, seed 42.
Times exclude setup and evaluation.

| Task (tokens) | PyTorch MPS | MLX reference | Optimized MLX | MLX speedup | Accuracy (MPS / MLX) |
| --- | ---: | ---: | ---: | ---: | ---: |
| JNLI (128) | 16.59 s | 15.92 s | **9.91 s** | **1.61×** | 83.36% / 84.06% |
| livedoor (384) | 44.96 s | 38.41 s | **27.64 s** | **1.39×** | 88.79% / 88.79% |

Optimized MLX matched the MLX reference byte for byte on final weights
and validation logits. Both use a [custom embedding backward pass](mlx_common.py)
to sum repeated token gradients in a fixed order.

Compare `train_s` and `accuracy` in the final JSON line. Matching
`weights_sha256` and `logits_sha256` verify the two MLX results.
Omit `--train-size` for the full dataset. The optional `--cls-only` flag
computes just the first query in the final training layer. Apply it to
both MLX commands when checking hashes. It can change BF16 rounding.

<details>
<summary>Earlier full training runs at fixed lengths</summary>

These runs used the default lengths (128 and 384), one epoch, batch 16 and
seed 42. Both MLX trainers produced byte-identical final weights and
validation logits on each task.

| Backend | JNLI time | Accuracy | livedoor time | Accuracy |
| --- | ---: | ---: | ---: | ---: |
| PyTorch MPS | 323.88 s | 94.12% | 258.38 s | 97.28% |
| MLX reference | 311.26 s | 93.26% | 221.38 s | 96.60% |
| Optimized MLX | 190.35 s | 93.26% | 158.56 s | 96.60% |

PyTorch MPS scored slightly higher on both tasks in these single-seed runs.
We haven't isolated the cause of the difference.

</details>

## Default MLX lookup

Use `--native-lookup` to change just the reference trainer's embedding
lookup to `w[ids]`, including its default backward pass.

```sh
for task in jnli livedoor; do
  python -m benchmark.mlx_standard "$task" --train-size 1024 --native-lookup
done
```

| Task | Native lookup | Fixed order | Optimized MLX | Speedup vs. native |
| --- | ---: | ---: | ---: | ---: |
| JNLI | 15.777 s | 15.923 s | 9.907 s | 1.59× |
| livedoor | 38.214 s | 38.411 s | 27.635 s | 1.38× |

The reference times differed by less than 1% in these single runs.
Validation logits matched across all three runs on each task. With native
lookup, the final weights matched on JNLI and differed on livedoor.
Use fixed order for byte-level comparisons.

## Long sequences

### Full-corpus accuracy

Use `--bucket-by-length` with an 8,192-token cap to retain every article
in full. The longest training article has 3,840 tokens and the longest
validation article has 5,061. Only one validation article exceeds 4,096
tokens, so this corpus cannot establish accuracy on 8,192-token documents.

The trainer groups examples by length, shuffles the training batches and
pads each batch to the next multiple of 128 within the cap. Validation
scores return to the original example order before hashing. The JSON field
`over_1024` counts correct predictions and examples longer than 1,024 tokens.

Batch 16 requires over 145 GB of active MLX memory for the reference run.

```sh
for engine in mlx_standard mlx_fast; do
  python -m benchmark.$engine livedoor --length 8192 --bucket-by-length --batch-size 16
done
```

M3 Ultra, MLX 0.32.5, one epoch, seed 42. Both trainers produced identical
final weights and validation logits. Each used 5,895 training articles.

| Trainer | Training | Validation accuracy | Over 1,024 tokens | Peak MLX memory |
| --- | ---: | ---: | ---: | ---: |
| MLX reference | 419.00 s | 97.89% (1,441/1,472) | 96.80% (121/125) | 145.3 GB |
| Optimized MLX | **295.84 s** | 97.89% (1,441/1,472) | 96.80% (121/125) | 122.9 GB |

Use a smaller batch on machines with less memory. This changes the number
of optimizer steps. Bucketing also changes the training order compared
with the fixed-length runs.

### Fixed-length timing

Speedup depends on the workload. At 1,024 tokens and batch 16, training
on 256 livedoor articles took 27.899 s with the reference and 19.867 s with the optimized trainer (1.40×).
Use `--length 1024 --train-size 256 --eval-size 256` with both MLX commands.

<details>
<summary>2,048–8,192 tokens, batch 1 and attention checkpointing</summary>

The default batch size is 16 through 1,024 tokens. It drops to 4 at 2,048
and 1 at 4,096 and 8,192 to limit attention memory. Override it with
`--batch-size`. For lower memory use, add `--checkpoint-attention` to
`mlx_fast` to recompute attention during backpropagation.

```sh
for length in 2048 4096 8192; do
  for engine in mlx_standard mlx_fast; do
    python -m benchmark.$engine livedoor --length "$length" --batch-size 1 --train-size 8 --eval-size 4
  done
done
python -m benchmark.mlx_fast livedoor --length 8192 --train-size 8 --eval-size 4 --checkpoint-attention
```

M3 Ultra, MLX 0.32.5, batch 1, seed 42, one epoch. These are short timing
checks with padded articles. Eight training examples and four validation
examples are too few to estimate accuracy. Both MLX trainers produced
byte-identical final weights and validation logits at each length.

| Tokens | MLX reference | Optimized MLX | Speedup | Optimized peak |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 | 2.805 s | 1.776 s | 1.58× | 9.0 GB |
| 4,096 | 6.420 s | 4.166 s | 1.54× | 19.4 GB |
| 8,192 | 18.656 s | 11.884 s | 1.57× | 57.7 GB |

At 8,192 tokens, attention checkpointing reduced peak MLX memory to
**24.1 GB** with a training time of **13.058 s** and the same hashes.
The score matrices still scale quadratically. Allow additional memory for
macOS and other processes.

</details>

## Attention microbenchmark

```sh
python -m benchmark.attention --batch 16 --length 384 --repeats 30
python -m benchmark.attention --batch 1 --length 8192 --repeats 10
```

Median forward and backward time on the M3 Ultra, using synthetic inputs
with 32 padding tokens. All outputs and input gradients matched exactly.

| Batch × tokens | Dense MLX | MLX SDPA | Optimized local attention |
| --- | ---: | ---: | ---: |
| 16 × 384 | 2.583 ms | 2.579 ms | **1.216 ms** |
| 1 × 8,192 | 64.736 ms | 64.797 ms | **11.997 ms** |

Each method warms up three times. Execution order rotates and `mx.eval`
synchronizes each sample. SDPA uses the same explicit mask and pre-scaled
queries as the other methods.

## Measurement details

Each pair uses the same checkpoint, classifier initialization, tokenizer
and batch order. All layers train with cross-entropy, BF16 compute, FP32
master weights and AdamW (learning rate 1e-5, weight decay 0.01). The scripts
save no trained model. Local attention skips whole blocks at length 384.
At length 128 it uses dense products.

<details>
<summary>Datasets and training settings</summary>

| Task | Input | Train / validation | Sequence length |
| --- | --- | ---: | ---: |
| [JGLUE JNLI](https://github.com/yahoojapan/JGLUE#jnli) | Sentence pair, 3 inference labels | 20,073 / 2,434 | 128 |
| [livedoor News](https://www.rondhuit.com/download.html#ldcc) | Title and body, 9 sections | 5,895 / 1,472 | 384 |

JNLI uses the official v1.3 splits. For livedoor, we hold out 20% of each
section rounded down, with split seed 42. Both tasks default to fixed-length padding
and truncation. `--train-size` and `--eval-size` cap each split after shuffling.

</details>

<details>
<summary>Timing, hardware and implementation differences</summary>

Apple M3 Ultra, macOS 26.5.1, Python 3.11, PyTorch 2.8.0, Transformers
4.53.3 and MLX 0.32.5. The MPS figures come from an earlier run with
the same inputs and settings.

Training time includes first-use compilation and optimizer updates.
`peak_memory_gb` reports peak active MLX memory through validation.
MLX evaluates the loss, weights and optimizer state each step. PyTorch
synchronizes MPS at epoch boundaries. `setup_s` includes downloads, tokenization
and model loading. `eval_s` includes reading logits back to the CPU.
`total_s` excludes interpreter startup, imports and checksums.

The MLX reference uses MLX SDPA and uncompiled AdamW. In both MLX trainers,
NumPy groups token IDs before MLX sums their gradients. The reference builds
a full vocabulary gradient each step. The optimized trainer works on the
rows used by up to 32 batches, then merges the [AdamW updates](../modernbert_mlx/kernels/window.py).

The optimized trainer also uses custom softmax and backward kernels, fused
QKV splitting and rotary embeddings, a GeGLU gradient lookup table and packed
AdamW state. After a Metal Performance Primitives (MPP) probe at startup,
the trainer selects [linear projections](../modernbert_mlx/kernels/projection.py)
by the actual batch size times the padded sequence length, including the
last partial batch. MPP requires 768–32,768 rows in multiples of 16.
Some long weight-gradient reductions stay on MLX. These thresholds were
tuned on the M3 Ultra.

PyTorch MPS provides a separate comparison. It casts the full embedding
table to BF16 each step. MLX casts only the selected rows. Both MLX trainers
share an evaluation path, while PyTorch uses Hugging Face ModernBERT.

</details>

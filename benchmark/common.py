"""Shared public inputs and timing for all three training scripts."""

import argparse
import hashlib
import json
import tarfile
from pathlib import Path
from time import perf_counter
from urllib.request import urlretrieve

import numpy as np

MODEL = "https://huggingface.co/sbintuitions/modernbert-ja-310m/resolve/77675fc96a7e445e982e2ba90246b816efc74ec6"
JNLI = "https://raw.githubusercontent.com/yahoojapan/JGLUE/6f071c09316baae89c3d083a90985b4b1cb9968c/datasets/jnli-v1.3"
NEWS = "https://www.rondhuit.com/download/ldcc-20140209.tar.gz"


def download(path, url, digest=None):
    if not path.exists():
        print("Downloading", path.name, flush=True)
        tmp = path.with_suffix(".part")
        urlretrieve(url, tmp)
        tmp.replace(path)
    if digest:
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Checksum mismatch, remove {path} and retry")
    return path


def jnli(cache, split):
    path = download(cache / f"{split}.json", f"{JNLI}/{split}-v1.3.json")
    labels = ["entailment", "neutral", "contradiction"]
    with path.open(encoding="utf8") as f:
        return [
            ((r["sentence1"], r["sentence2"]), labels.index(r["label"])) for r in map(json.loads, f)
        ]


def livedoor(cache):
    path = download(
        cache / "livedoor.tar.gz",
        NEWS,
        "b17606ed8c670013a3809100a9e6104701baab62cc019abc262111bd2acf1063",
    )
    train, valid = [], []
    rng = np.random.default_rng(42)
    articles = {}
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            name = Path(member.name)
            if len(name.parts) != 3 or name.suffix != ".txt" or name.name == "LICENSE.txt":
                continue
            lines = archive.extractfile(member).read().decode("utf8").splitlines()
            articles[name] = "\n".join(lines[2:])  # Exclude URL and date.
    for label, section in enumerate(sorted({p.parent for p in articles})):
        names = sorted(p for p in articles if p.parent == section)
        rng.shuffle(names)
        for i, name in enumerate(names):
            rows = valid if i < len(names) // 5 else train
            rows.append((articles[name], label))
    return train, valid


def prepare(args):
    from tokenizers import Tokenizer

    cache = args.cache
    cache.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "tokenizer.json"):
        download(cache / name, f"{MODEL}/{name}")
    download(
        cache / "model.safetensors",
        f"{MODEL}/model.safetensors",
        "96e31693fe9bc8b2900e47ddbf7a389e940bb20b165b44e182a490ff71fb17d3",
    )
    if args.dataset == "jnli":
        train, valid = jnli(cache, "train"), jnli(cache, "valid")
        classes, length = 3, 128
    else:
        train, valid = livedoor(cache)
        classes, length = 9, 384
    length = args.length or length
    tokenizer = Tokenizer.from_file(str(cache / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=length)
    tokenizer.enable_padding(length=length, pad_id=3)

    def tokenize(rows, limit, seed):
        np.random.default_rng(seed).shuffle(rows)
        texts, labels = zip(*rows[:limit])
        samples = tokenizer.encode_batch(list(texts))
        ids = np.array([s.ids for s in samples], np.int32)
        mask = np.array([s.attention_mask for s in samples], bool)
        return ids, mask, np.array(labels, np.int32)

    head = np.random.default_rng(args.seed).normal(0, 0.02, (classes, 768)).astype("float32")
    return head, tokenize(train, args.train_size, args.seed), tokenize(valid, args.eval_size, 42)


def default_batch_size(length):
    """Keep the default attention score budget close to 16 x 1024²."""
    return max(1, min(16, (16 * 1024**2) // max(1, length) ** 2))


def batches(data, batch_size, seed=None, *, bucket=False):
    ids, mask, labels = data
    order = np.arange(len(ids))
    rng = np.random.default_rng(seed)
    if seed is not None:
        rng.shuffle(order)
    if bucket:
        lengths = mask.sum(axis=1)
        order = order[np.argsort(lengths[order], kind="stable")]
    groups = [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
    if bucket and seed is not None:
        rng.shuffle(groups)
    for rows in groups:
        end = ids.shape[1]
        if bucket:
            longest = max(1, int(lengths[rows].max()))
            end = min(end, (longest + 127) // 128 * 128)
        yield ids[rows, :end], mask[rows, :end], labels[rows]


def evaluate_batches(predict, data, batch_size, *, bucket=False):
    """Keep scores in the original order for labels and the logits hash."""
    ids, mask, labels = data
    indexed = (ids, mask, np.arange(len(labels)))
    logits = None
    for inputs, valid, rows in batches(indexed, batch_size, bucket=bucket):
        scores = predict(inputs, valid)
        if logits is None:
            logits = np.empty((len(labels), scores.shape[1]), dtype=scores.dtype)
        logits[rows] = scores
    return logits


def weight_digest(params):
    digest = hashlib.sha256()
    for key in sorted(params):
        digest.update(key.encode())
        digest.update(np.ascontiguousarray(params[key]))
    return digest.hexdigest()


def run(name, setup):
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["jnli", "livedoor"])
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache/modernbert-mlx-fast")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument(
        "--batch-size",
        type=int,
        help="Default 16 through 1024 tokens, smaller for longer sequences",
    )
    parser.add_argument(
        "--length", type=int, help="Padded sequence length (default 128 for JNLI, 384 for livedoor)"
    )
    parser.add_argument(
        "--bucket-by-length",
        action="store_true",
        help="Group similar lengths and trim right padding in multiples of 128 tokens.",
    )
    parser.add_argument("--train-size", type=int)
    parser.add_argument("--eval-size", type=int)
    if name.startswith("mlx_"):
        parser.add_argument(
            "--cls-only",
            action="store_true",
            help="Compute only the first query in the final training layer.",
        )
    if name == "mlx_standard":
        parser.add_argument(
            "--native-lookup",
            action="store_true",
            help="Use MLX indexing and its default gradient for repeated token IDs.",
        )
    if name == "mlx_fast":
        parser.add_argument(
            "--checkpoint-attention",
            action="store_true",
            help="Recompute attention during backpropagation to reduce peak memory.",
        )
    args = parser.parse_args()
    if any(
        n is not None and n < 1
        for n in (args.epochs, args.batch_size, args.train_size, args.eval_size)
    ):
        parser.error("sizes and epochs must be positive")
    if args.length is not None and not 4 <= args.length <= 8192:
        parser.error("length must be between 4 and 8192")
    if args.batch_size is None:
        args.batch_size = default_batch_size(args.length or 1024)
    start = perf_counter()
    head, train, valid = prepare(args)
    options = {
        key: vars(args)[key]
        for key in ("cls_only", "checkpoint_attention", "native_lookup")
        if key in vars(args)
    }
    train_epoch, predict, get_weights = setup(args.cache, head, **options)
    ready = perf_counter()
    for epoch in range(args.epochs):
        loss = train_epoch(
            batches(train, args.batch_size, args.seed + epoch, bucket=args.bucket_by_length)
        )
        print(f"epoch={epoch + 1} last_loss={loss:.5f}", flush=True)
        if not np.isfinite(loss):
            raise ValueError("Non-finite loss")
    trained = perf_counter()
    logits = evaluate_batches(predict, valid, args.batch_size, bucket=args.bucket_by_length)
    if args.bucket_by_length:
        lengths = valid[1].sum(axis=1)
        options["bucket_by_length"] = True
        long = lengths > 1024
        options["over_1024"] = dict(
            count=int(long.sum()),
            correct=int((logits[long].argmax(axis=1) == valid[2][long]).sum()),
        )
    if not np.isfinite(logits).all():
        raise ValueError("Non-finite logits")
    correct = int((logits.argmax(axis=1) == valid[2]).sum())
    end = perf_counter()
    if name.startswith("mlx_"):
        import mlx.core as mx

        options["peak_memory_gb"] = round(mx.get_peak_memory() / 1e9, 3)
    print(
        json.dumps(
            dict(
                engine=name,
                **options,
                dataset=args.dataset,
                seed=args.seed,
                epochs=args.epochs,
                batch=args.batch_size,
                length=train[0].shape[1],
                train=len(train[0]),
                validation=len(logits),
                correct=correct,
                logits_sha256=hashlib.sha256(logits).hexdigest(),
                weights_sha256=weight_digest(get_weights()) if get_weights else None,
                accuracy=correct / len(logits),
                setup_s=round(ready - start, 3),
                train_s=round(trained - ready, 3),
                eval_s=round(end - trained, 3),
                total_s=round(end - start, 3),
            )
        )
    )

"""
Pretokenize shuffled FineWeb-Edu into NextLat .bin shards, split into val / part_a / part_b.

Source: karpathy/fineweb-edu-100b-shuffle, which is FineWeb-Edu's 100BT sample repackaged
into fully shuffled parquet shards (no extra filtering). We use it instead of streaming
HuggingFaceFW/fineweb-edu directly because the unshuffled sample is stored in ~62M-token
blocks per Common Crawl dump, so contiguous splits would differ in crawl-year mix.

Tokenization (GPT-2, EOS appended after every document) and the .bin format are NextLat's own
functions, imported from NextLat/data/fineweb/pretokenize_finewebedu.py, so the token streams
are identical to what NextLat's pretokenizer would produce for the same documents.

Documents are assigned in order: first to val until --val_tokens, then part_a until
--part_a_tokens, then part_b until --part_b_tokens. A document never straddles two splits.

Output layout (each part dir is directly usable as FineWebDataModule's fineweb_data_path):
    <output_dir>/val/fineweb_val_000000.bin
    <output_dir>/part_a/fineweb_train_000001.bin, ... + fineweb_val_000000.bin -> ../val/
    <output_dir>/part_b/fineweb_train_000001.bin, ... + fineweb_val_000000.bin -> ../val/
    <output_dir>/_PRETOKENIZE_DONE.json

Run from the repo root:
    uv run python scripts/pretokenize.py --num_workers 8
"""

import argparse
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "NextLat" / "data" / "fineweb"))
import pretokenize_finewebedu as nextlat_pretok  # noqa: E402

SOURCE_REPO = "karpathy/fineweb-edu-100b-shuffle"
SPLITS = ("val", "part_a", "part_b")
EOS_ID = 50256


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output_dir", default="data/fineweb")
    parser.add_argument("--val_tokens", type=int, default=20_000_000)
    parser.add_argument("--part_a_tokens", type=int, default=200_000_000)
    parser.add_argument("--part_b_tokens", type=int, default=300_000_000)
    parser.add_argument(
        "--shard_tokens",
        type=int,
        default=100_000_000,
        help="Tokens per .bin file. Keep 100M for compatibility with FineWebIterableDataset.",
    )
    parser.add_argument("--num_workers", type=int, default=1)
    parser.add_argument("--text_batch_size", type=int, default=1024)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


class ShardWriter:
    """
    Packs token arrays into NextLat shards for one split.
    Train splits are cut into fixed-size files of shard_tokens; val is always a single file,
    since FineWebDataModule only reads fineweb_val_000000.bin.
    """

    def __init__(self, split_dir: Path, split: str, shard_tokens: int):
        self.split_dir = split_dir
        self.split = split
        self.shard_tokens = shard_tokens
        self.pending: list[np.ndarray] = []
        self.count = 0
        self.shard_index = 0 if split == "val" else 1
        self.tokens_written = 0
        self.documents = 0
        self.files: list[str] = []

    @property
    def total_tokens(self) -> int:
        return self.tokens_written + self.count

    def add(self, tokens: np.ndarray) -> None:
        self.documents += 1
        if self.split == "val":
            self.pending.append(tokens)
            self.count += tokens.size
            return
        pos = 0
        while pos < tokens.size:
            take = min(self.shard_tokens - self.count, tokens.size - pos)
            self.pending.append(tokens[pos : pos + take])
            self.count += take
            pos += take
            if self.count == self.shard_tokens:
                self.flush()

    def flush(self) -> None:
        if self.count == 0:
            return
        if self.split == "val":
            filename = "fineweb_val_000000.bin"
        else:
            filename = f"fineweb_train_{self.shard_index:06d}.bin"
        nextlat_pretok._write_bin(self.split_dir / filename, np.concatenate(self.pending))
        print(f"[pretokenize] wrote {self.split}/{filename} tokens={self.count:,}")
        self.files.append(filename)
        self.tokens_written += self.count
        self.pending = []
        self.count = 0
        self.shard_index += 1


def iter_text_batches(text_batch_size: int, downloaded: list[str]):
    """Yield batches of non-empty document texts, walking the source shards in order."""
    shard = 0
    while True:
        filename = f"shard_{shard:05d}.parquet"
        path = hf_hub_download(SOURCE_REPO, filename, repo_type="dataset")
        downloaded.append(filename)
        parquet = pq.ParquetFile(path)
        for record_batch in parquet.iter_batches(batch_size=text_batch_size, columns=["text"]):
            texts = [t for t in record_batch.column("text").to_pylist() if t]
            if texts:
                yield texts
        shard += 1


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    done_marker = out_dir / "_PRETOKENIZE_DONE.json"
    if done_marker.exists() and not args.overwrite:
        print(f"[pretokenize] found done marker: {done_marker}. Skipping.")
        return

    split_dirs = {split: out_dir / split for split in SPLITS}
    for split_dir in split_dirs.values():
        split_dir.mkdir(parents=True, exist_ok=True)
        for stale in split_dir.glob("fineweb_*.bin"):
            stale.unlink()

    budgets = {"val": args.val_tokens, "part_a": args.part_a_tokens, "part_b": args.part_b_tokens}
    writers = {split: ShardWriter(split_dirs[split], split, args.shard_tokens) for split in SPLITS}
    downloaded: list[str] = []
    split_order = iter(SPLITS)
    split = next(split_order)

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    with mp.Pool(
        processes=args.num_workers,
        initializer=nextlat_pretok._init_worker_tokenizer,
        initargs=("gpt2",),
    ) as pool:
        token_batches = pool.imap(
            nextlat_pretok._tokenize_text_batch,
            iter_text_batches(args.text_batch_size, downloaded),
            chunksize=1,
        )
        for token_batch in token_batches:
            for tokens in token_batch:
                assert tokens[-1] == EOS_ID, "expected EOS appended after every document"
                writers[split].add(tokens)
                if writers[split].total_tokens >= budgets[split]:
                    writers[split].flush()
                    split = next(split_order, None)
                    if split is None:
                        break
            if split is None:
                break

    for part in ("part_a", "part_b"):
        link = split_dirs[part] / "fineweb_val_000000.bin"
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(Path("..") / "val" / "fineweb_val_000000.bin")

    summary = {
        "source_repo": SOURCE_REPO,
        "source_shards_downloaded": downloaded,
        "tokenizer": "gpt2",
        "eos_id": EOS_ID,
        "shard_tokens": args.shard_tokens,
        "assignment": "documents in source order: val, then part_a, then part_b",
        "splits": {
            s: {
                "budget_tokens": budgets[s],
                "tokens": writers[s].tokens_written,
                "documents": writers[s].documents,
                "files": writers[s].files,
            }
            for s in SPLITS
        },
    }
    done_marker.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[pretokenize] complete. Summary written to {done_marker}")


if __name__ == "__main__":
    main()

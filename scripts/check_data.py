"""
Sanity-check pretokenized FineWeb shards as the training code will see them.

Loads one batch through FineWebDataModule, decodes it, and checks EOS placement and
document-relative positions. Run from the repo root:
    uv run python scripts/check_data.py data/fineweb/part_a
"""

import argparse

import lightning as L
from omegaconf import OmegaConf
from transformers import AutoTokenizer

from nextlora.data.fineweb import FineWebDataModule
from nextlora.models.finetune import EOS_ID, document_position_ids

BASE_MODEL = "HuggingFaceFW/ablation-model-fineweb-edu"
VOCAB_SIZE = 50272


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("data_path", help="Folder with fineweb_train_*.bin and fineweb_val_000000.bin")
    parser.add_argument("--seq_len", type=int, default=1024)
    parser.add_argument("--tokenizer", default=BASE_MODEL, help="tokenizer used to decode rows (EOS must be 50256)")
    args = parser.parse_args()

    fabric = L.Fabric(accelerator="cpu", devices=1)
    fabric.launch()
    config = OmegaConf.create(
        {
            "data": {
                "fineweb_data_path": args.data_path,
                "num_train_files": 1000,
                "device_batch_size": 4,
                "num_workers": 0,
            },
            "model": {"block_size": args.seq_len},
        }
    )
    data = FineWebDataModule(fabric, config)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    assert tokenizer.eos_token_id == EOS_ID, f"unexpected EOS id {tokenizer.eos_token_id}"

    print(f"train files: {[f.name for f in data.train_files]}")
    print(f"val files:   {[f.name for f in data.val_files]}")

    for name, loader in [("train", data.train_dataloader()), ("val", data.val_dataloader())]:
        batch = next(iter(loader))["input_ids"]
        positions = document_position_ids(batch)
        row, row_positions = batch[0], positions[0]
        eos_idx = (row == EOS_ID).nonzero().flatten().tolist()

        print(f"\n=== {name} ===")
        print(f"batch: {tuple(batch.shape)} {batch.dtype}")
        assert batch.shape[1] == args.seq_len, "rows must be exactly seq_len tokens"
        assert batch.min() >= 0 and batch.max() < VOCAB_SIZE, "token id out of vocab range"

        eos_per_row = (batch == EOS_ID).sum(dim=1).tolist()
        print(f"EOS per row: {eos_per_row}  (expect a few; avg doc is ~1000 tokens)")
        assert sum(eos_per_row) > 0, "no EOS in the whole batch; wrong EOS id?"

        for i in eos_idx[:3]:
            window = row_positions[max(i - 2, 0) : i + 3].tolist()
            print(f"positions around EOS at {i}: {window}  (expect ..., n, 0, 1, 2)")
            assert row_positions[i] == 0, "position must reset to 0 at EOS"
            if i + 1 < args.seq_len:
                assert row_positions[i + 1] == 1, "first token after EOS must be position 1"

        print("decoded start of row 0:")
        print(repr(tokenizer.decode(row[:200].tolist())))
        if eos_idx:
            i = eos_idx[0]
            print("decoded around first EOS:")
            print(repr(tokenizer.decode(row[max(i - 30, 0) : i + 30].tolist())))

    print("\nall checks passed")


if __name__ == "__main__":
    main()

# Adapted from https://github.com/KellerJordan/modded-nanogpt

import torch
import random
from pathlib import Path
from torch.utils.data import IterableDataset, DataLoader
from transformers import GPT2TokenizerFast
import lightning as L  # Fabric



def _load_data_shard(file: Path):
    header = torch.from_file(str(file), False, 256, dtype=torch.int32)
    assert header[0] == 20240520, "magic number mismatch"
    assert header[1] == 1, "unsupported version"
    num_tokens = int(header[2])
    with file.open("rb", buffering=0) as f:
        tokens = torch.empty(num_tokens, dtype=torch.uint16)
        f.seek(256 * 4)
        nbytes = f.readinto(tokens.numpy())
        assert nbytes == 2 * num_tokens

    return tokens



class FineWebIterableDataset(IterableDataset):
    def __init__(self, files, seq_len, rank, world_size, shuffle=True, order_seed=0):
        self.files = files
        self.seq_len = seq_len
        self.rank = rank
        self.world_size = world_size
        self.shuffle = shuffle
        # 0: the epoch alone seeds the order, as in NextLat (the same order for every model seed).
        # Another value gives a different order of the same data (extension, for seed replicates).
        self.order_seed = order_seed
        self.epoch = 0  # default

        self.tokens_per_file = 100_000_000
        self.total_tokens = len(self.files) * self.tokens_per_file

    def __len__(self):
        num_sequences = self.total_tokens // self.seq_len
        sequences_per_rank = num_sequences // self.world_size
        return sequences_per_rank

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        files = self.files.copy()
        rng = random.Random(self.epoch if self.order_seed == 0 else f"order{self.order_seed}-epoch{self.epoch}")
        if self.shuffle:
            rng.shuffle(files)

        for file in files:
            tokens = _load_data_shard(file)
            num_possible_offsets = (len(tokens) - self.seq_len) // self.seq_len
            if num_possible_offsets <= 0:
                continue

            all_offsets = list(range(num_possible_offsets))
            rng.shuffle(all_offsets)
            local_offsets = all_offsets[self.rank :: self.world_size]

            for offset_index in local_offsets:
                start = offset_index * self.seq_len
                end = start + self.seq_len
                chunk = tokens[start:end]
                if len(chunk) < self.seq_len:
                    continue
                example = chunk.to(torch.long)
                yield {"input_ids": example, "labels": example}


class FineWebDataModule:
    """
    Data Module for FineWebEdu dataset.
    """

    def __init__(self, fabric: L.Fabric, config):
        self.fabric = fabric
        self.data_dir = Path(config.data.fineweb_data_path)
        self.num_train_files = config.data.num_train_files
        self.batch_size = config.data.device_batch_size
        self.seq_len = config.model.block_size

        self.tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
        self.vocab_size = self.tokenizer.vocab_size

        self.train_files = sorted(self.data_dir.glob("fineweb_train_*.bin"))
        self.train_files = self.train_files[
            : self.num_train_files
        ]  # Each train file has 100M tokens
        assert len(self.train_files) > 0, "No train bin files found."

        val_path = self.data_dir / "fineweb_val_000000.bin"
        self.val_files = [val_path] if val_path.exists() else []
        assert len(self.val_files) > 0, "No val bin files found"

        self.train_dataset = None
        self.val_dataset = None

        self.rank = self.fabric.global_rank
        self.world_size = self.fabric.world_size
        self.epoch = 0  # default epoch
        self.order_seed = config.data.get("order_seed", 0) or 0  # training data only; val keeps its fixed order
        self.num_workers = config.data.num_workers

        assert self.num_workers >= 0, "num_workers must be >= 0"

    def set_epoch(self, epoch: int):
        self.epoch = epoch
        if self.train_dataset is not None:
            self.train_dataset.set_epoch(epoch)
        if self.val_dataset is not None:
            self.val_dataset.set_epoch(epoch)

    def train_dataloader(self):
        self.train_dataset = FineWebIterableDataset(
            files=self.train_files,
            seq_len=self.seq_len,
            rank=self.rank,
            world_size=self.world_size,
            shuffle=True,
            order_seed=self.order_seed,
        )
        self.train_dataset.set_epoch(self.epoch)
        dataloader = DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            pin_memory=True,
            drop_last=True,
        )
        return self.fabric.setup_dataloaders(dataloader)

    def val_dataloader(self):
        if not self.val_files:
            return None
        self.val_dataset = FineWebIterableDataset(
            files=self.val_files,
            seq_len=self.seq_len,
            rank=self.rank,
            world_size=self.world_size,
            shuffle=False,
        )
        self.val_dataset.set_epoch(self.epoch)
        dataloader = DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            pin_memory=True,
            drop_last=True,
        )
        return self.fabric.setup_dataloaders(dataloader)

    def update_config(self, config):
        config.model.vocab_size = self.vocab_size

    def get_tokenizer(self):
        return self.tokenizer

    def prepare_batch(self, batch):
        return batch["input_ids"]



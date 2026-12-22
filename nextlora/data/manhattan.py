"""
Manhattan taxi rides (Vafa et al., 2024) as NextLat uses them (NextLat/data/manhattan_dataset.py,
NextLat/config/manhattan/): random walks between a pickup and a dropoff intersection, tokenized as
[origin, destination, direction, ..., direction, end] with NextLat's vocabulary (HF dataset
JaydenTeoh/manhattan). Vafa et al.'s released random-walks model uses the same token ids, which
scripts/manhattan_prepare.py checks.

Rows are packed as NextLat packs them (data/utils.py: ConstantLengthDataset, pretokenized,
append_concat_token=False, no_invalid_starts=True): documents are buffered (block_size * 1024
tokens), shuffled, concatenated, and cut into block_size rows that each start at a document start;
the last document of a row may be cut, and its remainder is skipped.

One deliberate difference from NextLat's own models: a document starts at its origin and ends with
`end`, as in Vafa et al.'s training, so the pretrained model sees what it was trained on. NextLat
treats `end` as the first token of the next document instead. Everything that depends on the
boundary (attention mask, positions, which states and targets the losses skip) follows from
document_starts() below, the counterpart of NextLat's `batch == eos_token_id`.
"""

import importlib
import json
import pickle
import random
from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import lightning as L
import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset

from nextlora.data.fineweb import _load_data_shard

HF_REPO = "JaydenTeoh/manhattan"
PAD_ID, END_ID = 0, 1
# NextLat's context_length for Manhattan (data/manhattan_dataset.py: update_config): the origin and
# the destination are given, not predicted, so they are never next-token or NextLat targets
CONTEXT_LENGTH = 1
DIRECTIONS = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")
GRAPH_FILES = ("valid_turns.pkl", "node_and_direction_to_neighbor.pkl", "shortest_paths.pkl", "eval_pairs_dist50.pkl", "all_pairs.pkl")


def document_starts(batch: torch.Tensor) -> torch.Tensor:
    """True at the first token of each document: the row start and every token after `end`."""
    starts = torch.zeros_like(batch, dtype=torch.bool)
    starts[:, 0] = True
    starts[:, 1:] = batch[:, :-1] == END_ID
    return starts


# ---------------------------------------------------------------------------------------------
# Graph files and vocabulary
# ---------------------------------------------------------------------------------------------

class _GraphUnpickler(pickle.Unpickler):
    """The graph files hold only lists, tuples, dicts and ints: refuse any other class."""

    ALLOWED = {("builtins", n) for n in ("list", "dict", "set", "frozenset", "tuple")} | {
        ("collections", "defaultdict"), ("collections", "OrderedDict")}

    def find_class(self, module, name):
        module = {"__builtin__": "builtins"}.get(module, module)
        if (module, name) not in self.ALLOWED:
            raise pickle.UnpicklingError(f"{module}.{name} is not allowed in a Manhattan graph file")
        return getattr(importlib.import_module(module), name)


def load_pickle(path):
    with open(path, "rb") as f:
        return _GraphUnpickler(f).load()


def load_vocab(path) -> dict:
    """word -> id, from NextLat's tokenizer_meta.json (or the same dict saved with the model)."""
    data = json.loads(Path(path).read_text())
    vocab = data.get("word_to_id", data)
    assert vocab["<pad>"] == PAD_ID and vocab["end"] == END_ID, "unexpected special-token ids"
    return vocab


@dataclass
class Graph:
    """Manhattan's street graph in token form, with NextLat's checks (data/manhattan_dataset.py)."""

    word_to_id: dict
    valid_turns: dict  # node -> legal directions
    neighbor: dict  # (node, direction) -> node
    shortest_paths: dict = field(default_factory=dict)  # (origin, destination) -> steps
    eval_pairs: list = field(default_factory=list)  # pairs with a shortest path of at most 50 steps
    all_pairs: list = field(default_factory=list)  # every pickup-dropoff pair (the OOD pairs)

    def __post_init__(self):
        self.id_to_word = {i: w for w, i in self.word_to_id.items()}
        self.valid_turns = defaultdict(list, self.valid_turns)
        self.dir_ids = {d: self.word_to_id[d] for d in DIRECTIONS}
        self.id_to_dir = {i: d for d, i in self.dir_ids.items()}
        # (node, direction) moves in reverse, for sampling prefixes that arrive at a given node
        self.previous_turns, self.previous_nodes = defaultdict(list), defaultdict(list)
        for node, moves in self.valid_turns.items():
            for move in moves:
                nxt = self.neighbor[(node, move)]
                self.previous_turns[nxt].append(move)
                self.previous_nodes[(nxt, move)].append(node)

    @classmethod
    def load(cls, data_dir, big: bool = True) -> "Graph":
        data_dir = Path(data_dir)
        kwargs = {}
        if big:
            kwargs = {"shortest_paths": load_pickle(data_dir / "shortest_paths.pkl"),
                      "eval_pairs": load_pickle(data_dir / "eval_pairs_dist50.pkl"),
                      "all_pairs": load_pickle(data_dir / "all_pairs.pkl")}
        return cls(load_vocab(data_dir / "tokenizer_meta.json"), load_pickle(data_dir / "valid_turns.pkl"),
                   load_pickle(data_dir / "node_and_direction_to_neighbor.pkl"), **kwargs)

    def node_id(self, node) -> int:
        return self.word_to_id.get(str(node), PAD_ID)

    def words(self, ids) -> list:
        """Decoded words; pad tokens are dropped, as NextLat's SimpleTokenizer.decode drops them."""
        return [self.id_to_word[int(i)] for i in ids if int(i) != PAD_ID]

    def check(self, ids) -> tuple:
        """
        NextLat's is_valid_sequence: (reached_end, is_valid). reached_end: every turn legal and `end`
        emitted at the destination (Vafa et al.'s valid traversal); is_valid: every turn legal.
        """
        words = self.words(ids)
        try:
            node, destination = int(words[0]), int(words[1])
        except (ValueError, IndexError):
            return False, False
        for word in words[2:]:
            if word == "end":
                return node == destination, True
            if word not in self.valid_turns[node]:
                return False, False
            node = self.neighbor[(node, word)]
        return False, True

    def sample_prefix(self, node, destination, k: int, rng: random.Random) -> list:
        """
        A random k-step traversal that arrives at `node`, as [origin, destination, directions...]
        (NextLat's and Vafa et al.'s sample_length_k_prefix_from_state).
        """
        state, directions = node, []
        for _ in range(k):
            direction = rng.choice(self.previous_turns[state])
            state = rng.choice(self.previous_nodes[(state, direction)])
            directions.append(direction)
        return [str(state), str(destination)] + directions[::-1]

    def encode(self, words) -> list:
        return [self.word_to_id.get(str(w), PAD_ID) for w in words]


# ---------------------------------------------------------------------------------------------
# Packed rows
# ---------------------------------------------------------------------------------------------

def split_documents(tokens: np.ndarray) -> np.ndarray:
    """(start, end) offsets of the documents in a token stream; every document ends with `end`."""
    ends = np.flatnonzero(tokens == END_ID) + 1
    assert len(ends) and ends[-1] == len(tokens), "a Manhattan token file must end with `end`"
    return np.stack([np.concatenate(([0], ends[:-1])), ends], axis=1)


def pack_rows(tokens: np.ndarray, docs: np.ndarray, block: int, rng: random.Random | None):
    """
    NextLat's ConstantLengthDataset (pretokenized, no_invalid_starts=True) over one buffer of
    documents: shuffle the documents (if rng), concatenate them, and cut block-token rows that each
    start at a document start, jumping by block after each row; shuffle the rows (if rng).
    """
    order = list(range(len(docs)))
    if rng is not None:
        rng.shuffle(order)
    stream = np.concatenate([tokens[docs[i, 0]:docs[i, 1]] for i in order])
    lengths = docs[order, 1] - docs[order, 0]
    starts = np.concatenate(([0], np.cumsum(lengths)[:-1])).tolist()
    rows, i = [], 0
    while i + block <= len(stream):
        k = bisect_left(starts, i)  # the next document start at or after i
        if k == len(starts):
            break
        i = starts[k]
        if i + block > len(stream):
            break
        rows.append(stream[i:i + block])
        i += block
    if rng is not None:
        rng.shuffle(rows)
    return rows


class ManhattanPackedDataset(IterableDataset):
    """Packed rows from Manhattan token files (NextLat's .bin format, uint16 ids)."""

    def __init__(self, files, block: int, shuffle: bool, order_seed: int = 0, buffer_rows: int = 1024):
        self.files, self.block, self.shuffle = list(files), block, shuffle
        self.order_seed, self.buffer_tokens = order_seed, block * buffer_rows  # NextLat's max_buffer_size
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        # as in FineWeb: the epoch alone seeds the order (the same for every model seed), unless
        # data.order_seed asks for a different order of the same data
        rng = random.Random(self.epoch if self.order_seed == 0 else f"order{self.order_seed}-epoch{self.epoch}")
        files = self.files.copy()
        if self.shuffle:
            rng.shuffle(files)
        for file in files:
            tokens = _load_data_shard(Path(file)).numpy()
            docs = split_documents(tokens)
            doc_tokens = docs[:, 1] - docs[:, 0]
            first = 0
            while first < len(docs):
                # fill the buffer up to buffer_tokens, as NextLat's buffer does
                last = int(np.searchsorted(np.cumsum(doc_tokens[first:]), self.buffer_tokens)) + first + 1
                for row in pack_rows(tokens, docs[first:last], self.block, rng if self.shuffle else None):
                    example = torch.from_numpy(row.astype(np.int64))
                    yield {"input_ids": example, "labels": example}
                first = last


class ManhattanDataModule:
    """Train rows (shuffled) and val rows (fixed order) from data.manhattan_data_path."""

    def __init__(self, fabric: L.Fabric, config):
        self.fabric = fabric
        self.data_dir = Path(config.data.manhattan_data_path)
        self.batch_size = config.data.device_batch_size
        self.block = config.model.block_size
        self.train_files = sorted(self.data_dir.glob("train_*.bin"))[: config.data.num_train_files]
        assert self.train_files, f"no train_*.bin in {self.data_dir}: run scripts/manhattan_prepare.py data"
        self.val_files = [self.data_dir / "val_000000.bin"]
        assert self.val_files[0].exists(), f"{self.val_files[0]} missing: run scripts/manhattan_prepare.py data"
        self.order_seed = config.data.get("order_seed", 0) or 0
        self.num_workers = config.data.num_workers
        self.epoch = 0

    def _loader(self, files, shuffle):
        dataset = ManhattanPackedDataset(files, self.block, shuffle, self.order_seed if shuffle else 0)
        dataset.set_epoch(self.epoch)
        loader = DataLoader(dataset, batch_size=self.batch_size, num_workers=self.num_workers,
                            pin_memory=True, drop_last=True)
        return self.fabric.setup_dataloaders(loader)

    def train_dataloader(self):
        return self._loader(self.train_files, shuffle=True)

    def val_dataloader(self):
        return self._loader(self.val_files, shuffle=False)

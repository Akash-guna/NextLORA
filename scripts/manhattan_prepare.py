"""
Prepare the Manhattan extension: NextLat's tokenized taxi rides and Vafa et al.'s pretrained
random-walks model as W0.

    uv run python scripts/manhattan_prepare.py data   # token files + graph files -> data/manhattan/
    uv run python scripts/manhattan_prepare.py w0     # Vafa et al.'s model -> output/manhattan/w0

data: downloads train shards and two held-out shards of the HF dataset JaydenTeoh/manhattan (NextLat's
pretokenized random walks, the data Vafa et al.'s model was trained on) and writes them as uint16 token
files in NextLat's .bin format, one trip after another, each ending with `end`:
  train_000000.bin ...   training rows (each shard: ~250k trips, ~13M tokens)
  val_000000.bin         held-out shard 0: validation rows, cost, drift and latent rank
  test_000000.bin        held-out shard 3: the next-token test and the in-distribution trips
plus NextLat's graph files (valid turns, neighbours, shortest paths, evaluation pairs, all pairs)
and its vocabulary (tokenizer_meta.json).

w0: downloads Vafa et al.'s random-walks checkpoint (github.com/keyonvafa/world-model-evaluation,
Google Drive, 17.8 GB with the optimizer state; resumable) and saves the model alone as a Hugging
Face GPT-2 in float32 (1.49B parameters: 48 layers, width 1600, 25 heads, vocabulary 4,587),
with dropout set to 0 (NextLat trains without dropout; it has no effect in eval mode). The
checkpoint is read with an unpickler that accepts only the six globals it contains (tensors, float
storage, lists, dicts and the original tokenizer, whose vocabulary is checked against NextLat's).
If Google Drive refuses the download (quota), download model.ckpt in a browser from the
random-walks folder of Vafa et al.'s checkpoints and pass --ckpt.
"""

import argparse
import collections
import json
import pickle
import shutil
import sys
import time
import types
import urllib.request
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nextlora.data import manhattan  # noqa: E402

CKPT_URL = "https://drive.usercontent.google.com/download?id=1RkR6PbUGW5aSheJpKFzk-kEdVa6O9P9X&export=download&confirm=t"
CKPT_BYTES = 17_815_668_173
ARCH = dict(n_layer=48, n_embd=1600, n_head=25)  # Vafa et al.'s random-walks model (utils.load_model)
NUM_TRAIN_SHARDS, NUM_HELDOUT_SHARDS = 363, 4


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    data = sub.add_parser("data")
    data.add_argument("--out", default="data/manhattan")
    data.add_argument("--train-shards", type=int, default=16, help="of 363; 16 give ~190M tokens after packing")
    w0 = sub.add_parser("w0")
    w0.add_argument("--ckpt", default="data/manhattan/vafa-random-walks.ckpt")
    w0.add_argument("--out", default="output/manhattan/w0")
    w0.add_argument("--vocab", default="data/manhattan/tokenizer_meta.json", help="NextLat's vocabulary, to compare")
    w0.add_argument("--keep-ckpt", action="store_true", help="keep the 17.8 GB checkpoint after converting")
    return parser.parse_args()


# ---------------------------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------------------------

def write_bin(path: Path, tokens: np.ndarray) -> None:
    """NextLat's token file format (data/fineweb): 256 int32 header (magic, version, count), then uint16."""
    assert tokens.max() < 2**16
    header = np.zeros(256, dtype=np.int32)
    header[:3] = (20240520, 1, len(tokens))
    with open(path, "wb") as f:
        f.write(header.tobytes())
        f.write(tokens.astype(np.uint16).tobytes())


def parquet_tokens(path) -> tuple:
    """All trips of a shard as one token stream, checking each ends with `end` and has no other."""
    import pyarrow.parquet as pq

    column = pq.read_table(path, columns=["input_ids"]).column("input_ids").combine_chunks()
    tokens = column.flatten().to_numpy().astype(np.int64)
    offsets = column.offsets.to_numpy()
    assert (tokens[offsets[1:] - 1] == manhattan.END_ID).all(), f"{path}: a trip does not end with `end`"
    assert (tokens == manhattan.END_ID).sum() == len(offsets) - 1, f"{path}: `end` inside a trip"
    return tokens, len(offsets) - 1


def prepare_data(args) -> None:
    from huggingface_hub import hf_hub_download

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    def fetch(name):
        return hf_hub_download(manhattan.HF_REPO, name, repo_type="dataset")

    for name in ("tokenizer_meta.json", "manifest.json", *manhattan.GRAPH_FILES):
        shutil.copy(fetch(name), out / name)
        print(f"{name} -> {out / name}")
    vocab = manhattan.load_vocab(out / "tokenizer_meta.json")
    print(f"vocabulary: {len(vocab)} tokens")
    graph = manhattan.Graph.load(out, big=False)
    print(f"graph: {len(graph.valid_turns)} intersections, {len(graph.neighbor)} legal moves")

    files = [(f"heldout/heldout-{0:05d}-of-{NUM_HELDOUT_SHARDS:05d}.parquet", "val_000000.bin"),
             (f"heldout/heldout-{3:05d}-of-{NUM_HELDOUT_SHARDS:05d}.parquet", "test_000000.bin")]
    files += [(f"train/train-{i:05d}-of-{NUM_TRAIN_SHARDS:05d}.parquet", f"train_{i:06d}.bin") for i in range(args.train_shards)]
    total = 0
    for name, target in files:
        if (out / target).exists():
            print(f"{target} exists, skipped")
            continue
        start = time.perf_counter()
        tokens, trips = parquet_tokens(fetch(name))
        write_bin(out / target, tokens)
        total += len(tokens) if target.startswith("train") else 0
        print(f"{name}: {trips:,} trips, {len(tokens):,} tokens -> {target} ({time.perf_counter() - start:.0f}s)")
    print(f"done; new training tokens: {total:,}")


# ---------------------------------------------------------------------------------------------
# w0
# ---------------------------------------------------------------------------------------------

def download(url: str, path: Path, size: int, attempts: int = 20) -> None:
    """Resumable download (HTTP range requests) to path.part, renamed when complete."""
    part = path.with_suffix(path.suffix + ".part")
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(attempts):
        have = part.stat().st_size if part.exists() else 0
        if have == size:
            part.rename(path)
            return
        request = urllib.request.Request(url, headers={"Range": f"bytes={have}-", "User-Agent": "Mozilla/5.0"})
        try:
            with urllib.request.urlopen(request, timeout=120) as response, open(part, "ab") as f:
                kind = response.headers.get("Content-Type", "")
                if "html" in kind:
                    raise SystemExit("Google Drive returned a web page instead of the file (quota?). Download "
                                     "model.ckpt in a browser and pass --ckpt.")
                start, last = time.perf_counter(), have
                while chunk := response.read(64 << 20):
                    f.write(chunk)
                    have += len(chunk)
                    if have - last > (1 << 30):
                        print(f"  {have / 1e9:.1f} / {size / 1e9:.1f} GB ({(have - last) / 1e6 / (time.perf_counter() - start):.0f} MB/s)", flush=True)
                        start, last = time.perf_counter(), have
        except (OSError, urllib.error.URLError) as e:
            print(f"  download interrupted at {have / 1e9:.2f} GB ({e}); retrying ({attempt + 1}/{attempts})", flush=True)
            time.sleep(10)
    raise SystemExit(f"download incomplete after {attempts} attempts: {part}")


class _TokenizerState:
    """Stand-in for Vafa et al.'s SimpleTokenizer (saved from __main__): keeps its pickled state."""

    def __setstate__(self, state):
        self.state = state


class _CheckpointUnpickler(pickle.Unpickler):
    """Only the globals Vafa et al.'s checkpoint contains; torch.load handles the storages itself."""

    ALLOWED = {
        ("torch._utils", "_rebuild_tensor_v2"): torch._utils._rebuild_tensor_v2,
        ("collections", "OrderedDict"): collections.OrderedDict,
        ("collections", "defaultdict"): collections.defaultdict,
        ("builtins", "list"): list,
        ("__main__", "SimpleTokenizer"): _TokenizerState,
    }

    def find_class(self, module, name):
        module = {"__builtin__": "builtins"}.get(module, module)
        if (module, name) not in self.ALLOWED:
            raise pickle.UnpicklingError(f"{module}.{name} is not expected in the Manhattan checkpoint")
        return self.ALLOWED[(module, name)]


RESTRICTED_PICKLE = types.SimpleNamespace(Unpickler=_CheckpointUnpickler, load=pickle.load, __name__="restricted_pickle")


def load_checkpoint(path) -> dict:
    """The Lightning checkpoint, memory-mapped (the optimizer state is never read into memory)."""
    return torch.load(path, map_location="cpu", mmap=True, weights_only=False, pickle_module=RESTRICTED_PICKLE)


def convert(ckpt: dict, out: Path, arch: dict = ARCH, vocab_path=None):
    """Vafa et al.'s GPT2LMHeadModel (the Lightning module's `model`) as a float32 HF model in out."""
    from transformers import GPT2Config, GPT2LMHeadModel

    word_to_id = ckpt["hyper_parameters"]["tokenizer"].state["word_to_id"]
    assert word_to_id["end"] == manhattan.END_ID and word_to_id["<pad>"] == manhattan.PAD_ID
    if vocab_path is not None and Path(vocab_path).exists():
        assert manhattan.load_vocab(vocab_path) == word_to_id, "the model's vocabulary differs from NextLat's"
        print("vocabulary: identical to NextLat's tokenizer_meta.json")
    state = {k.removeprefix("model."): v for k, v in ckpt["state_dict"].items() if k.startswith("model.")}
    vocab = state["transformer.wte.weight"].shape[0]
    assert vocab == len(word_to_id), (vocab, len(word_to_id))
    config = GPT2Config(vocab_size=vocab, n_positions=state["transformer.wpe.weight"].shape[0], **arch,
                        resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0,
                        bos_token_id=manhattan.END_ID, eos_token_id=manhattan.END_ID, pad_token_id=manhattan.PAD_ID)
    model = GPT2LMHeadModel(config)
    assert torch.equal(state["lm_head.weight"], state["transformer.wte.weight"]), "expected tied embeddings"
    missing, unexpected = model.load_state_dict(state, strict=False)
    buffers = [k for k in unexpected if k.endswith((".attn.bias", ".attn.masked_bias"))]
    assert not missing and set(unexpected) == set(buffers), (missing, unexpected)
    loaded = dict(model.state_dict())
    assert all(torch.equal(loaded[k], v) for k, v in state.items() if k in loaded), "weights changed in loading"
    model = model.float().eval()
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    (out / "manhattan_vocab.json").write_text(json.dumps({"word_to_id": word_to_id}))
    n = sum(p.numel() for p in model.parameters())
    print(f"saved W0 ({n / 1e9:.3f}B parameters, float32, trained {ckpt.get('global_step')} steps) to {out}")
    return model


def prepare_w0(args) -> None:
    ckpt_path, out = Path(args.ckpt), Path(args.out)
    if (out / "config.json").exists():
        print(f"{out} exists, skipped")
        return
    if not ckpt_path.exists():
        print(f"downloading Vafa et al.'s random-walks checkpoint ({CKPT_BYTES / 1e9:.1f} GB) to {ckpt_path}", flush=True)
        download(CKPT_URL, ckpt_path, CKPT_BYTES)
    with open(ckpt_path, "rb") as f:
        assert f.read(4) == b"PK\x03\x04", f"{ckpt_path} is not a torch checkpoint"
    convert(load_checkpoint(ckpt_path), out, vocab_path=args.vocab)
    if not args.keep_ckpt:
        ckpt_path.unlink()
        print(f"removed {ckpt_path}")


if __name__ == "__main__":
    args = parse_args()
    {"data": prepare_data, "w0": prepare_w0}[args.command](args)

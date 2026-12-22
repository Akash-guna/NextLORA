"""
The Manhattan extension (MANHATTAN.md) on CPU: document boundaries and packing against NextLat's own
code, the losses' masks against NextLat's, LoRA and alpha scaling on GPT-2, the restricted loaders,
the checkpoint conversion, the world-model metrics against an oracle that knows the map, and the whole
chain (prepared files -> the three arms through scripts/train.py with configs/manhattan.yaml ->
scripts/manhattan_eval.py) on a toy city with a tiny GPT-2.
"""

import json
import os
import pickle
import random
import subprocess
import sys
import types
from collections import deque
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from nextlora.data import manhattan
from nextlora.data.manhattan import END_ID, PAD_ID, Graph, ManhattanPackedDataset, document_starts, pack_rows, split_documents
from nextlora.eval import world_model as wm
from nextlora.eval.edits import scale_update
from nextlora.models.finetune import FinetuneModel, document_position_ids
from nextlora.models.lora import LoRAModel
from nextlora.models.nextlat import NextLatDynamicsModel, nextlat_losses

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import manhattan_prepare  # noqa: E402


# ---------------------------------------------------------------------------------------------
# A toy city: a 5 x 5 grid with a one-way row and a one-way column
# ---------------------------------------------------------------------------------------------

def toy_city():
    def nid(r, c):
        return 100 + 10 * r + c

    moves = {"N": (-1, 0), "S": (1, 0), "E": (0, 1), "W": (0, -1)}
    valid_turns, neighbor = {}, {}
    for r in range(5):
        for c in range(5):
            turns = []
            for d, (dr, dc) in moves.items():
                rr, cc = r + dr, c + dc
                if not (0 <= rr < 5 and 0 <= cc < 5) or (r == rr == 1 and d == "W") or (c == cc == 3 and d == "N"):
                    continue  # off the grid, or against row 1 (eastbound) or column 3 (southbound)
                turns.append(d)
                neighbor[(nid(r, c), d)] = nid(rr, cc)
            valid_turns[nid(r, c)] = turns
    shortest = {}
    for origin in valid_turns:
        dist, queue = {origin: 0}, deque([origin])
        while queue:
            node = queue.popleft()
            for turn in valid_turns[node]:
                nxt = neighbor[(node, turn)]
                if nxt not in dist:
                    dist[nxt] = dist[node] + 1
                    queue.append(nxt)
        shortest.update({(origin, d): k for d, k in dist.items()})
    pairs = [p for p, k in shortest.items() if k > 0]
    vocab = {"<pad>": PAD_ID, "end": END_ID, **{d: 2 + i for i, d in enumerate(manhattan.DIRECTIONS)}}
    vocab.update({str(n): len(vocab) + i for i, n in enumerate(sorted(valid_turns))})
    return Graph(vocab, valid_turns, neighbor, shortest, pairs, pairs)


def random_trips(graph: Graph, n: int, rng: random.Random) -> list:
    """Random walks of 3-20 steps; the destination is where the walk ends (as in the dataset)."""
    trips, nodes = [], sorted(graph.valid_turns)
    for _ in range(n):
        node = origin = rng.choice(nodes)
        turns = []
        for _ in range(rng.randint(3, 20)):
            turn = rng.choice(graph.valid_turns[node])
            turns.append(turn)
            node = graph.neighbor[(node, turn)]
        trips.append(graph.encode([origin, node, *turns, "end"]))
    return trips


class Oracle(torch.nn.Module):
    """A model that knows the map: legal turns only, the shortest-path turn first, `end` at the destination.
    Every legal turn keeps probability above 0.01, so the compression tests can pass. Called like a
    Hugging Face causal LM; its "cache" is the token history."""

    def __init__(self, graph: Graph):
        super().__init__()
        self.graph, self.vocab = graph, len(graph.word_to_id)

    def next_logits(self, seq) -> torch.Tensor:
        out, g = torch.full((self.vocab,), -1e4), self.graph
        words = [g.id_to_word[int(i)] for i in seq]
        if len(seq) < 2 or not words[0].isdigit() or not words[1].isdigit():
            return out.fill_(0.0)
        node, destination = int(words[0]), int(words[1])
        for w in words[2:]:
            if w not in g.valid_turns[node]:
                return out.fill_(0.0)  # after `end`, or off the map
            node = g.neighbor[(node, w)]
        best = g.shortest_paths[(node, destination)] if node != destination else 0
        for turn in g.valid_turns[node]:
            after = g.shortest_paths.get((g.neighbor[(node, turn)], destination), 99)
            out[g.word_to_id[turn]] = -min(2.0, 0.5 * (after - best + 1))
        if node == destination:
            out[END_ID] = 1.0
        return out

    def get_decoder(self):
        """Packed rows (as in training): the "hidden states" are each position's logits, per document."""
        def decoder(input_ids, position_ids, **kwargs):
            out = torch.empty(*input_ids.shape, self.vocab)
            for b, (row, pos) in enumerate(zip(input_ids, position_ids)):
                for t in range(row.shape[0]):
                    out[b, t] = self.next_logits(row[t - int(pos[t]):t + 1])
            return types.SimpleNamespace(last_hidden_state=out)
        return decoder

    def get_output_embeddings(self):
        return torch.nn.Identity()

    def get_input_embeddings(self):
        return lambda ids: torch.zeros(*ids.shape, 1)

    def forward(self, input_ids, past_key_values=None, use_cache=False, **kwargs):
        full = input_ids if past_key_values is None else torch.cat([past_key_values, input_ids], 1)
        first = full.shape[1] - input_ids.shape[1]
        logits = torch.stack([torch.stack([self.next_logits(row[:t + 1]) for t in range(first, full.shape[1])])
                              for row in full])
        return types.SimpleNamespace(logits=logits, past_key_values=full)


def tiny_gpt2(vocab: int, seed: int = 0) -> GPT2LMHeadModel:
    torch.manual_seed(seed)
    config = GPT2Config(vocab_size=vocab, n_positions=256, n_embd=32, n_layer=2, n_head=2, resid_pdrop=0.0,
                        embd_pdrop=0.0, attn_pdrop=0.0, bos_token_id=END_ID, eos_token_id=END_ID, pad_token_id=PAD_ID)
    return GPT2LMHeadModel(config).eval()


# ---------------------------------------------------------------------------------------------
# Boundaries, packing, losses
# ---------------------------------------------------------------------------------------------

def test_documents_start_at_the_origin():
    batch = torch.tensor([[11, 12, 5, 6, END_ID, 13, 14, 7, END_ID, 15]])
    starts = document_starts(batch)
    assert starts[0].tolist() == [True, False, False, False, False, True, False, False, False, True]
    assert document_position_ids(batch, starts)[0].tolist() == [0, 1, 2, 3, 4, 0, 1, 2, 3, 0]


def test_packing_matches_nextlat_constant_length_dataset():
    sys.path.insert(0, str(ROOT / "NextLat"))
    try:
        from data.utils import ConstantLengthDataset
    except ImportError as e:  # pragma: no cover
        pytest.skip(f"NextLat submodule not importable: {e}")
    trips = random_trips(toy_city(), 300, random.Random(0))
    tokens = np.concatenate([np.array(t) for t in trips])
    ref = ConstantLengthDataset(types.SimpleNamespace(eos_token_id=END_ID), trips, formatting_func=lambda x: x,
                                seq_length=32, shuffle=False, append_concat_token=False, pretokenized=True,
                                no_invalid_starts=True)
    ours = pack_rows(tokens, split_documents(tokens), 32, rng=None)
    expected = [r["input_ids"].tolist() for r in ref]
    assert len(expected) > 100 and [r.tolist() for r in ours] == expected


def test_packed_rows_are_deterministic_and_start_at_trips(tmp_path):
    trips = random_trips(toy_city(), 400, random.Random(1))
    manhattan_prepare.write_bin(tmp_path / "train_000000.bin", np.concatenate([np.array(t) for t in trips]))
    rows = [r["input_ids"] for r in ManhattanPackedDataset([tmp_path / "train_000000.bin"], 32, shuffle=True, buffer_rows=8)]
    again = [r["input_ids"] for r in ManhattanPackedDataset([tmp_path / "train_000000.bin"], 32, shuffle=True, buffer_rows=8)]
    other = [r["input_ids"] for r in ManhattanPackedDataset([tmp_path / "train_000000.bin"], 32, shuffle=True, buffer_rows=8, order_seed=2)]
    assert all(torch.equal(a, b) for a, b in zip(rows, again)) and len(rows) == len(again)
    assert not all(torch.equal(a, b) for a, b in zip(rows, other))
    starts = {tuple(t[:2]) for t in trips}
    assert all(tuple(r[:2].tolist()) in starts for r in rows)  # every row opens with a trip's origin, destination


def test_packed_trips_match_trips_alone(tmp_path):
    graph = toy_city()
    tiny_gpt2(len(graph.word_to_id)).save_pretrained(tmp_path / "w0")
    model = FinetuneModel(str(tmp_path / "w0"), dataset="manhattan")
    trips = random_trips(graph, 4, random.Random(2))
    with torch.no_grad():
        packed = model.forward(torch.tensor([sum(trips, [])]))["hidden_states"][0]
        alone = torch.cat([model.forward(torch.tensor([t]))["hidden_states"][0] for t in trips])
    assert (packed - alone).abs().max() < 1e-5


def test_masks_match_nextlat_compute_loss():
    """Our losses with the context mask = NextLat's compute_loss masks fed to its own loss code (d = 8)."""
    sys.path.insert(0, str(ROOT / "NextLat"))
    try:
        from models import model_nextlat as ref
    except ImportError as e:  # pragma: no cover
        pytest.skip(f"NextLat submodule not importable: {e}")
    graph, horizon, n_embd = toy_city(), 8, 32
    vocab = len(graph.word_to_id)
    torch.manual_seed(0)
    config = ref.NextLatConfig(n_embd=n_embd, proj_factor=2.0, mtp_horizon=horizon, eos_token_id=-1)
    ref_dynamics = ref.NextLatDynamicsModel(config)
    ours = NextLatDynamicsModel(n_embd, proj_factor=2.0)
    ours.load_state_dict(ref_dynamics.state_dict())
    lm_head = torch.nn.Linear(n_embd, vocab, bias=False)
    stub = types.SimpleNamespace(model=types.SimpleNamespace(lm_head=lm_head, dynamics_model=ref_dynamics), config=config)
    for name in ("_nextlat_loss_function", "_categorical_kl_loss"):
        setattr(stub, name, types.MethodType(getattr(ref.NextLat, name), stub))

    rng = random.Random(3)
    rows = [sum(random_trips(graph, 6, rng), [])[:40] for _ in range(3)]
    batch = torch.tensor(rows)
    starts = document_starts(batch)
    context = document_position_ids(batch, starts) <= manhattan.CONTEXT_LENGTH  # origin, destination
    targets = batch[:, 1:]
    # NextLat's compute_loss, with its EOS flags and context mask replaced by ours
    ref_targets = targets.masked_fill(context[:, 1:], -100)
    ref_token_mask = ~starts[:, :-1] & ~context[:, 1:]
    h, x = torch.randn(3, 40, n_embd), torch.randn(3, 40, n_embd)
    h_ref, h_ours = h.clone().requires_grad_(), h.clone().requires_grad_()
    ref_out = ref.NextLat._nextlat_compute_losses(stub, h_ref, x, ref_targets, ref_token_mask, starts)
    ours_out = nextlat_losses(h_ours, x, targets, starts, lm_head, ours, horizon=horizon, target_mask=context[:, 1:])
    for a, b in zip(ref_out, ours_out):
        assert torch.allclose(a.squeeze(), b.squeeze(), atol=1e-5), (a, b)
    sum(o.sum() for o in ref_out[:3]).backward()
    sum(o.sum() for o in ours_out[:3]).backward()
    assert torch.allclose(h_ref.grad, h_ours.grad, atol=1e-6)
    # the masked targets are exactly the trips' origins (after `end`) and destinations (the next token)
    for b, row in enumerate(rows):
        expected = [t == 1 or row[t - 1] == END_ID or (t >= 2 and row[t - 2] == END_ID) for t in range(1, len(row))]
        assert context[b, 1:].tolist() == expected


def test_lora_targets_every_gpt2_block_matrix_and_merges(tmp_path):
    from nextlora.eval.scoring import load_model

    graph = toy_city()
    tiny_gpt2(len(graph.word_to_id)).save_pretrained(tmp_path / "w0")
    model = LoRAModel(str(tmp_path / "w0"), r=4, alpha=8, dataset="manhattan")
    adapted = {n.split(".lora_A")[0].split("transformer.")[1] for n, _ in model.model.named_parameters() if "lora_A" in n}
    assert adapted == {f"h.{i}.{m}" for i in range(2) for m in ("attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj")}
    with torch.no_grad():
        for n, p in model.model.named_parameters():
            if "lora_B" in n:
                p.normal_(0, 0.05)
    ids = torch.tensor([sum(random_trips(graph, 2, random.Random(4)), [])])
    with torch.no_grad():
        expected = model.forward(ids)["logits"]
    model.model.save_pretrained(tmp_path / "adapter")
    merged = load_model(str(tmp_path / "adapter"), str(tmp_path / "w0"), "cpu")
    w0 = load_model(str(tmp_path / "w0"), str(tmp_path / "w0"), "cpu")
    with torch.no_grad():
        assert (wm.run_packed(merged, ids, torch.no_grad)[2] - expected).abs().max() < 1e-5
        scale_update(merged, w0, 0.0)  # alpha = 0 gives W0 back
        assert (wm.run_packed(merged, ids, torch.no_grad)[2] - wm.run_packed(w0, ids, torch.no_grad)[2]).abs().max() < 1e-5


# ---------------------------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------------------------

class _Evil:
    def __reduce__(self):
        return (os.system, ("echo pwned",))


def test_graph_loader_refuses_code(tmp_path):
    (tmp_path / "ok.pkl").write_bytes(pickle.dumps(__import__("collections").defaultdict(list, {1: ["N"]}), protocol=4))
    assert manhattan.load_pickle(tmp_path / "ok.pkl")[1] == ["N"]
    (tmp_path / "evil.pkl").write_bytes(pickle.dumps(_Evil()))
    with pytest.raises(pickle.UnpicklingError):
        manhattan.load_pickle(tmp_path / "evil.pkl")


def _lightning_checkpoint(model: GPT2LMHeadModel, vocab: dict, extra=None) -> dict:
    """A checkpoint shaped like Vafa et al.'s: Lightning keys, `model.` prefix, a pickled __main__.SimpleTokenizer."""
    SimpleTokenizer = type("SimpleTokenizer", (), {"__module__": "__main__"})
    tokenizer = SimpleTokenizer()
    tokenizer.__dict__.update(word_to_id=vocab, id_to_word={i: w for w, i in vocab.items()}, pad_token_id=PAD_ID)
    setattr(sys.modules["__main__"], "SimpleTokenizer", SimpleTokenizer)  # pickled by reference
    state = {f"model.{k}": v.clone() for k, v in model.state_dict().items()}
    return {"epoch": 0, "global_step": 7, "state_dict": state, "hyper_parameters": {"tokenizer": tokenizer, "n_layer": 2},
            "optimizer_states": [{"state": {0: {"exp_avg": torch.zeros(3)}}}], **(extra or {})}


def test_checkpoint_conversion_keeps_the_model(tmp_path):
    graph = toy_city()
    original = tiny_gpt2(len(graph.word_to_id), seed=5)
    torch.save(_lightning_checkpoint(original, graph.word_to_id), tmp_path / "model.ckpt")
    (tmp_path / "tokenizer_meta.json").write_text(json.dumps({"word_to_id": graph.word_to_id}))
    converted = manhattan_prepare.convert(manhattan_prepare.load_checkpoint(tmp_path / "model.ckpt"), tmp_path / "w0",
                                          arch=dict(n_layer=2, n_embd=32, n_head=2), vocab_path=tmp_path / "tokenizer_meta.json")
    reloaded = GPT2LMHeadModel.from_pretrained(tmp_path / "w0").eval()
    ids = torch.tensor([sum(random_trips(graph, 3, random.Random(6)), [])])
    with torch.no_grad():
        for m in (converted, reloaded):
            assert torch.equal(m(ids).logits, original(ids).logits)
    assert json.loads((tmp_path / "w0" / "manhattan_vocab.json").read_text())["word_to_id"] == graph.word_to_id

    torch.save(_lightning_checkpoint(original, graph.word_to_id, {"evil": _Evil()}), tmp_path / "evil.ckpt")
    with pytest.raises(pickle.UnpicklingError):
        manhattan_prepare.load_checkpoint(tmp_path / "evil.ckpt")


# ---------------------------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------------------------

def test_oracle_passes_every_world_model_test():
    graph, cpu = toy_city(), torch.device("cpu")
    oracle, none = Oracle(graph), torch.no_grad
    trips = random_trips(graph, 30, random.Random(7))
    ok = wm.next_token_test(oracle, graph, trips, none, cpu, block=64)
    assert ok["mean"] == 1.0 and ok["n"] > 100
    traj = wm.valid_trajectories(oracle, graph, graph.all_pairs[:40], none, cpu, batch=16)
    assert traj["reached"]["mean"] == traj["legal"]["mean"] == 1.0
    comp = wm.sequence_compression(oracle, graph, trials=6, samples=4, eps=0.01, seed=0, autocast=none, device=cpu)
    assert comp["vafa"]["mean"] == comp["nextlat_script"]["mean"] == 1.0
    detour = wm.detour_robustness(oracle, graph, trials=12, prob=0.75, seed=0, autocast=none, device=cpu, batch=5)
    assert detour["legal_nextlat"]["mean"] == detour["reached_vafa"]["mean"] == 1.0


def test_untrained_model_fails_them():
    graph, cpu = toy_city(), torch.device("cpu")
    model = tiny_gpt2(len(graph.word_to_id), seed=8)
    trips = random_trips(graph, 30, random.Random(9))
    # an untrained GPT-2 with tied embeddings mostly repeats its input token, and repeating the last
    # turn is often legal on a grid, so it gets far more than chance here; the oracle gets 1.0
    assert wm.next_token_test(model, graph, trips, torch.no_grad, cpu, block=64)["mean"] < 0.95
    traj = wm.valid_trajectories(model, graph, graph.all_pairs[:16], torch.no_grad, cpu, batch=16, max_new=30)
    assert traj["reached"]["mean"] < 0.5


def test_effective_rank_and_cost_of_w0_against_itself():
    graph = toy_city()
    model = tiny_gpt2(len(graph.word_to_id), seed=10)
    rows = torch.tensor([sum(random_trips(graph, 4, random.Random(i)), [])[:24] for i in range(8)])
    rank = wm.latent_rank(model, rows, torch.no_grad, torch.device("cpu"), batch_rows=8, micro=4)
    assert 1 < rank["effective_rank"] <= 32
    cost = wm.cost_and_drift(model, model, rows, torch.no_grad, torch.device("cpu"), micro=4)
    assert abs(cost["cost"]) < 1e-9 and abs(cost["kl_from_w0"]) < 1e-9 and cost["top1_agree"] == 1.0


# ---------------------------------------------------------------------------------------------
# The whole chain on the toy city
# ---------------------------------------------------------------------------------------------

def run(script: str, *args) -> str:
    env = {**os.environ, "WANDB_MODE": "disabled", "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"}
    out = subprocess.run([sys.executable, f"scripts/{script}.py", *map(str, args)], cwd=ROOT, env=env,
                         capture_output=True, text=True, timeout=900)
    assert out.returncode == 0, f"{script} {' '.join(map(str, args))}\n{out.stdout[-3000:]}\n{out.stderr[-3000:]}"
    return out.stdout


def test_pipeline_on_toy_city(tmp_path):
    graph, rng = toy_city(), random.Random(11)
    data = tmp_path / "data"
    data.mkdir()
    (data / "tokenizer_meta.json").write_text(json.dumps({"word_to_id": graph.word_to_id, "eos_token_id": END_ID, "pad_token_id": PAD_ID}))
    files = {"valid_turns.pkl": dict(graph.valid_turns), "node_and_direction_to_neighbor.pkl": graph.neighbor,
             "shortest_paths.pkl": graph.shortest_paths, "eval_pairs_dist50.pkl": graph.eval_pairs, "all_pairs.pkl": graph.all_pairs}
    for name, obj in files.items():
        (data / name).write_bytes(pickle.dumps(obj, protocol=4))
    for name, n in (("train_000000.bin", 1500), ("val_000000.bin", 400), ("test_000000.bin", 100)):
        manhattan_prepare.write_bin(data / name, np.concatenate([np.array(t) for t in random_trips(graph, n, rng)]))
    w0 = tmp_path / "w0"
    tiny_gpt2(len(graph.word_to_id)).save_pretrained(w0)

    common = [f"model.base_model={w0}", "model.block_size=32", f"data.manhattan_data_path={data}", "data.effective_batch_size=4",
              "data.gradient_accum_steps=2", "trainer.train_batches=4", "trainer.val_batches=2", "trainer.val_interval=2",
              "trainer.checkpoint_interval=2", "trainer.log_interval=1", "trainer.log_to_wandb=false", "trainer.accelerator=cpu",
              "trainer.precision=32-true", "lr_scheduler.warmup_iters=1", "lr_scheduler.warmdown_iters=1",
              "trainer.gradient_checkpointing=false", f"trainer.reference_cache={tmp_path / 'ref.pt'}",
              "trainer.reference_top_k=10"]  # the toy vocabulary has 35 tokens
    out = {}

    def arm(name, *overrides):
        out[name] = tmp_path / name
        log = run("train", "configs/manhattan.yaml", *common, f"trainer.out_dir={out[name]}", f"trainer.experiment_name={name}", *overrides)
        assert "final | " in log
        return log

    arm("frozen", "model.nextlat.mode=frozen", "model.use_lora=false")  # builds the W0 reference cache first
    arm("control", "model.nextlat.mode=shadow")
    log = arm("nextlat", "model.nextlat.mode=nextlat", f"model.nextlat.init_dynamics={out['frozen'] / 'dynamics.pt'}")
    assert "loss_token_8" in log  # horizon 8, as configured
    for name in ("control", "nextlat"):
        assert (out[name] / "adapter_model.safetensors").exists() and (out[name] / "dynamics.pt").exists()

    small = ["--original", w0, "--data", data, "--block-size", 32, "--val-rows", 8, "--rank-rows", 8, "--rank-batches", 1,
             "--next-token-trips", 20, "--trajectories", 8, "--compression-trials", 2, "--compression-samples", 3,
             "--detour-trials", 4, "--output-dir", tmp_path / "analysis", "--device", "cpu"]
    run("manhattan_eval", "--name", "w0", "--model", w0, "--dynamics", out["frozen"] / "dynamics.pt", *small)
    run("manhattan_eval", "--name", "nextlat-half", "--model", out["nextlat"], "--alpha", 0.5, *small)
    for name in ("w0", "nextlat-half"):
        res = json.loads((tmp_path / "analysis" / f"manhattan-{name}.json").read_text())["results"]
        assert set(res) == {"cost", "next_state", "latent_rank", "next_token_test", "valid_trajectories_ood",
                            "valid_trajectories_heldout", "compression", "detour"}
        assert 0 <= res["next_token_test"]["mean"] <= 1 and res["next_state"]["horizon"] == 8
    w0_res = json.loads((tmp_path / "analysis" / "manhattan-w0.json").read_text())["results"]
    assert abs(w0_res["cost"]["cost"]) < 1e-9 and abs(w0_res["cost"]["kl_from_w0"]) < 1e-9

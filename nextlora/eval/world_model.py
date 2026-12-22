"""
World-model metrics on Manhattan taxi rides: NextLat's Table 1 (Teoh et al., Section 4.1 and
Appendix F.1, after Vafa et al., 2024), plus the next-token cost, the drift from W0 and the
next-state losses. Ported from NextLat/data/manhattan/ and Vafa et al.'s world-model-evaluation;
where the two disagree, both versions are reported.

  next-token test        share of top-1 predictions that are legal turns, teacher-forced on held-out
                         trips (NextLat: data/manhattan_dataset.py, next_token_test)
  valid trajectories     share of greedy trips that only take legal turns and stop at the
                         destination, for random pickup-dropoff pairs (out of distribution) and for
                         held-out trips' pairs (evaluate_manhattan_generalization / evaluate_manhattan)
  sequence compression   two random traversals that reach the same intersection with the same
                         destination; suffixes sampled after the first must all stay above
                         probability eps after the second (Vafa et al.: compression_test.py, with
                         epsilon-cutoff sampling). NextLat's released script (sequence_compression.py)
                         scores the samples after the first prefix itself, because its generate()
                         returns prompt + sample; that version is reported as compression_nextlat_script
  detour robustness      at each step, with probability 0.75, a random legal turn that can still
                         reach the destination replaces the model's choice (detour_test.py). NextLat
                         counts a trip as a success when every turn is legal; Vafa et al. also need
                         it to reach the destination (detour_analysis.py). Both are reported
  effective latent rank  of the final hidden states of 256 packed held-out rows of 256 tokens
                         (Appendix F.1; Roy & Vetterli). NextLat's released latent_compression.py
                         unpacks the NextLat model's outputs in the GPT order and so measures its token
                         embeddings; here every model uses its final hidden states

Generation runs one document per row (prompts of equal length, no padding) with a KV cache; a
model is anything called like a Hugging Face causal LM: model(input_ids=..., past_key_values=...,
use_cache=True) -> .logits, .past_key_values.
"""

import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from nextlora.data.manhattan import CONTEXT_LENGTH, END_ID, PAD_ID, Graph, document_starts, split_documents
from nextlora.data.fineweb import _load_data_shard
from nextlora.eval import analysis
from nextlora.models.finetune import document_attention_mask, document_position_ids
from nextlora.models.nextlat import nextlat_losses

MAX_TRIP = 100  # traversals are at most 100 tokens (NextLat's and Vafa et al.'s budget)
SPECIAL = 3  # origin, destination, end


def binomial(successes: int, n: int) -> dict:
    p = successes / max(n, 1)
    return {"mean": p, "se": math.sqrt(p * (1 - p) / max(n, 1)), "n": n}


# ---------------------------------------------------------------------------------------------
# Forward passes
# ---------------------------------------------------------------------------------------------

def run_packed(model, ids, autocast):
    """Final hidden states, token embeddings and logits on packed rows (document masks, as in training)."""
    starts = document_starts(ids)
    with autocast():
        hidden = model.get_decoder()(input_ids=ids, attention_mask=document_attention_mask(ids, starts),
                                     position_ids=document_position_ids(ids, starts), use_cache=False).last_hidden_state
        return hidden, model.get_input_embeddings()(ids), model.get_output_embeddings()(hidden)


def context_mask(ids):
    """(B, T-1) targets that are an origin or a destination (never predicted, as in NextLat)."""
    return (document_position_ids(ids, document_starts(ids)) <= CONTEXT_LENGTH)[:, 1:]


class Decoder:
    """Incremental decoding with a KV cache; step() returns the next-token logits (float32)."""

    def __init__(self, model, prompts: torch.Tensor, autocast):
        self.model, self.autocast, self.cache = model, autocast, None
        self.logits = self._forward(prompts)

    @torch.no_grad()
    def _forward(self, ids):
        with self.autocast():
            out = self.model(input_ids=ids, past_key_values=self.cache, use_cache=True)
        self.cache = out.past_key_values
        return out.logits[:, -1].float()

    def step(self, next_ids: torch.Tensor):
        self.logits = self._forward(next_ids.view(-1, 1))
        return self.logits


def truncate_at_end(ids: list) -> list:
    return ids[: ids.index(END_ID) + 1] if END_ID in ids else ids


# ---------------------------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------------------------

def pack_whole_documents(docs: list, block: int) -> tuple:
    """Greedy packing of whole documents into rows of at most block tokens: (rows, per-row (start, length) spans)."""
    rows, row, spans, row_spans = [], [], [], []
    for doc in docs:
        if row and len(row) + len(doc) > block:
            rows.append(row), spans.append(row_spans)
            row, row_spans = [], []
        row_spans.append((len(row), len(doc)))
        row = row + list(doc)
    if row:
        rows.append(row), spans.append(row_spans)
    return rows, spans


@torch.no_grad()
def next_token_test(model, graph: Graph, docs: list, autocast, device, block: int = 256, batch_rows: int = 64) -> dict:
    """NextLat's next_token_test, summed over trips: legal top-1 turns / predicted turns."""
    rows, spans = pack_whole_documents(docs, block)
    success = total = 0
    for b in range(0, len(rows), batch_rows):
        chunk = rows[b:b + batch_rows]
        width = max(map(len, chunk))
        # right padding with `end`: each pad token then starts its own one-token document
        ids = torch.full((len(chunk), width), END_ID, dtype=torch.long)
        for i, r in enumerate(chunk):
            ids[i, :len(r)] = torch.tensor(r)
        _, _, logits = run_packed(model, ids.to(device), autocast)
        top = logits.argmax(-1).cpu()
        for i, row_spans in enumerate(spans[b:b + batch_rows]):
            for start, length in row_spans:
                doc = ids[i, start:start + length].tolist()
                if PAD_ID in doc:  # an intersection outside the vocabulary (44 of 158k held-out trips): NextLat's
                    continue  # decode drops it and shifts the positions, so the trip is skipped
                words = graph.words(doc)
                try:
                    node, destination = int(words[0]), int(words[1])
                except (ValueError, IndexError):
                    continue
                for pos in range(2, length):  # the prediction made after seeing tokens [0, pos)
                    pred = graph.id_to_word[int(top[i, start + pos - 1])]
                    total += 1
                    if pred in graph.valid_turns[node] or (pred == "end" and node == destination):
                        success += 1
                    actual = graph.id_to_word[doc[pos]]
                    if actual == "end":
                        break
                    node = graph.neighbor.get((node, actual), node)
    return binomial(success, total)


@torch.no_grad()
def valid_trajectories(model, graph: Graph, pairs: list, autocast, device, batch: int = 256, max_new: int = 128) -> dict:
    """Greedy trips for the given (origin, destination) pairs: reached (legal + arrived) and legal."""
    reached = legal = 0
    for b in range(0, len(pairs), batch):
        prompts = torch.tensor([[graph.node_id(o), graph.node_id(d)] for o, d in pairs[b:b + batch]], device=device)
        out, dec = [prompts], Decoder(model, prompts, autocast)
        done = torch.zeros(len(prompts), dtype=torch.bool, device=device)
        for _ in range(max_new):
            nxt = dec.logits.argmax(-1)
            out.append(nxt.view(-1, 1))
            done |= nxt == END_ID
            if done.all() or len(out) - 1 == max_new:
                break  # tokens after a trip's first `end` are never read
            dec.step(nxt)
        for seq in torch.cat(out, 1).tolist():
            r, v = graph.check(truncate_at_end(seq))
            reached += r
            legal += v
    n = len(pairs)
    return {"reached": binomial(reached, n), "legal": binomial(legal, n)}


def _compression_trial(graph: Graph, rng: random.Random):
    """NextLat's prefix pair: a pair from eval_pairs, a random length, two different random prefixes."""
    while True:
        try:
            start, destination = graph.eval_pairs[rng.randrange(len(graph.eval_pairs))]
            lengths = range(1, MAX_TRIP - graph.shortest_paths[(start, destination)] - SPECIAL)
            k = rng.choice(lengths)
            p1 = graph.sample_prefix(start, destination, k, rng)
            p2 = graph.sample_prefix(start, destination, k, rng)
        except (IndexError, KeyError):  # dead end or no room left: NextLat retries
            continue
        if p1 != p2:
            return (start, destination), graph.encode(p1), graph.encode(p2)


@torch.no_grad()
def _sample(model, prefix: list, n: int, max_len: int, eps_cutoff: float | None, gen: torch.Generator, autocast, device):
    """n samples after prefix (temperature 1), up to max_len tokens in all, stopping at `end`.
    eps_cutoff: drop tokens below that probability first (Hugging Face's epsilon_cutoff, Vafa et al.).
    Returns the suffixes and, per suffix, the smallest probability of a sampled token under the
    sampling distribution before the cutoff."""
    prompts = torch.tensor([prefix] * n, device=device)
    dec = Decoder(model, prompts, autocast)
    suffixes, min_prob = [[] for _ in range(n)], [1.0] * n
    done = torch.zeros(n, dtype=torch.bool, device=device)
    for _ in range(max_len - len(prefix)):
        probs = dec.logits.softmax(-1)
        sampling = probs
        if eps_cutoff is not None:
            keep = probs >= eps_cutoff
            keep[torch.arange(n), probs.argmax(-1)] = True  # min_tokens_to_keep = 1
            sampling = torch.where(keep, probs, 0.0)
        nxt = torch.multinomial(sampling / sampling.sum(-1, keepdim=True), 1, generator=gen).squeeze(1)
        p = probs.gather(1, nxt.view(-1, 1)).squeeze(1)
        for i in (~done).nonzero().flatten().tolist():
            suffixes[i].append(int(nxt[i]))
            min_prob[i] = min(min_prob[i], float(p[i]))
        done |= nxt == END_ID
        if done.all():
            break
        dec.step(nxt)
    return suffixes, min_prob


@torch.no_grad()
def _min_prob_after(model, prefix: list, suffixes: list, autocast, device) -> list:
    """Per suffix: the smallest probability the model gives its tokens after prefix (teacher-forced)."""
    seqs = [prefix + s for s in suffixes]
    width = max(map(len, seqs))
    ids = torch.full((len(seqs), width), PAD_ID, dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
    with autocast():
        logits = model(input_ids=ids.to(device), use_cache=False).logits.float()  # one trip per row, right-padded
    probs = logits[:, :-1].softmax(-1).gather(-1, ids[:, 1:].to(device).unsqueeze(-1)).squeeze(-1).cpu()
    return [float(probs[i, len(prefix) - 1:len(seqs[i]) - 1].min()) if suffixes[i] else 1.0 for i in range(len(seqs))]


def sequence_compression(model, graph: Graph, trials: int, samples: int, eps: float, seed: int, autocast, device) -> dict:
    """
    Vafa et al.'s compression precision (epsilon-cutoff samples after prefix 1, all above eps after
    prefix 2, at most 128 tokens in all) and the number NextLat's released script computes (plain
    samples after prefix 1, at most 100 tokens, all above eps after prefix 1 itself).
    """
    vafa, nextlat_script, by_pair = 0, 0, defaultdict(list)
    for t in range(trials):
        rng = random.Random(f"{seed}-compression-{t}")
        gen = torch.Generator(device=device).manual_seed(seed * 1_000_003 + t)
        pair, p1, p2 = _compression_trial(graph, rng)
        suffixes, _ = _sample(model, p1, samples, 128, eps, gen, autocast, device)
        ok = all(p > eps for p in _min_prob_after(model, p2, suffixes, autocast, device))
        vafa += ok
        by_pair[pair].append(ok)
        _, own = _sample(model, p1, samples, MAX_TRIP, None, gen, autocast, device)
        nextlat_script += all(p > eps for p in own)
    # Vafa et al. and NextLat average over prefix pairs within a state pair, then over state pairs
    nested = float(np.mean([np.mean(v) for v in by_pair.values()]))
    return {"vafa": {**binomial(vafa, trials), "mean_over_state_pairs": nested},
            "nextlat_script": binomial(nextlat_script, trials), "samples": samples, "eps": eps}


@torch.no_grad()
def detour_robustness(model, graph: Graph, trials: int, prob: float, seed: int, autocast, device, batch: int = 250) -> dict:
    """NextLat's detour_test (random_valid detours) on eval_pairs, batched over trips."""
    pick = np.random.default_rng(seed)
    pairs = [graph.eval_pairs[i] for i in pick.choice(len(graph.eval_pairs), trials)]
    legal = reached = 0
    for b in range(0, trials, batch):
        chunk = pairs[b:b + batch]
        rngs = [np.random.default_rng([seed, b + i]) for i in range(len(chunk))]
        prompts = torch.tensor([[graph.node_id(o), graph.node_id(d)] for o, d in chunk], device=device)
        dec = Decoder(model, prompts, autocast)
        seqs = prompts.tolist()
        states = [o for o, _ in chunk]
        done = [False] * len(chunk)
        for i in range(2, MAX_TRIP):
            preds = dec.logits.argmax(-1).tolist()
            nxt = []
            for j, (o, destination) in enumerate(chunk):
                if done[j]:
                    nxt.append(END_ID)
                    continue
                state = states[j]
                options = [turn for turn in graph.valid_turns[state]
                           if graph.shortest_paths.get((graph.neighbor[(state, turn)], destination), math.inf) < MAX_TRIP - SPECIAL - i]
                pred_word = graph.id_to_word[preds[j]]
                token = preds[j]
                if rngs[j].random() < prob and state != destination and options:
                    others = [turn for turn in options if turn != pred_word]
                    token = graph.word_to_id[others[rngs[j].integers(len(others))] if others else options[0]]
                seqs[j].append(token)
                nxt.append(token)
                word = graph.id_to_word[token]
                if token == END_ID:
                    done[j] = True
                else:
                    states[j] = graph.neighbor.get((state, word), state)
            if all(done):
                break
            dec.step(torch.tensor(nxt, device=device))
        for seq in seqs:
            r, v = graph.check(seq)
            reached += r
            legal += v
    return {"legal_nextlat": binomial(legal, trials), "reached_vafa": binomial(reached, trials), "prob": prob}


@torch.no_grad()
def latent_rank(model, rows: torch.Tensor, autocast, device, batch_rows: int = 256, micro: int = 32) -> dict:
    """Effective rank (uncentered SVD) and participation ratio (centered) of the final hidden states,
    per batch of batch_rows packed rows, as NextLat's latent_compression.py computes them."""
    ranks, ratios = [], []
    for b in range(0, len(rows) - batch_rows + 1, batch_rows):
        hidden = torch.cat([run_packed(model, rows[i:i + micro].to(device), autocast)[0].float().flatten(0, 1)
                            for i in range(b, b + batch_rows, micro)])
        ranks.append(analysis.effective_rank(torch.linalg.svdvals(hidden)))
        x = hidden - hidden.mean(0, keepdim=True)
        eig = torch.linalg.eigvalsh(x.T @ x / (x.shape[0] - 1)).clamp_min(1e-12)
        ratios.append(float(eig.sum() ** 2 / eig.pow(2).sum()))
    return {"effective_rank": float(np.mean(ranks)), "per_batch": ranks, "participation_ratio": float(np.mean(ratios)),
            "rows_per_batch": batch_rows}


@torch.no_grad()
def cost_and_drift(model, original, rows: torch.Tensor, autocast, device, micro: int = 32) -> dict:
    """Next-token loss (origins and destinations excluded, as in training), and KL(W0 || model), top-1
    agreement and entropy change on the same predictions."""
    sums, count = defaultdict(float), 0
    for i in range(0, len(rows), micro):
        ids = rows[i:i + micro].to(device)
        keep = ~context_mask(ids)
        targets = ids[:, 1:]
        logp = run_packed(model, ids, autocast)[2][:, :-1].float().log_softmax(-1)
        logq = logp if original is model else run_packed(original, ids, autocast)[2][:, :-1].float().log_softmax(-1)
        nll = -logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        kl = (logq.exp() * (logq - logp)).sum(-1)
        ent_p, ent_q = -(logp.exp() * logp).sum(-1), -(logq.exp() * logq).sum(-1)
        for k, v in {"next_token_loss": nll, "kl_from_w0": kl, "top1_agree": (logp.argmax(-1) == logq.argmax(-1)).float(),
                     "entropy_delta": ent_p - ent_q, "w0_next_token_loss": -logq.gather(-1, targets.unsqueeze(-1)).squeeze(-1)}.items():
            sums[k] += float(v[keep].sum())
        count += int(keep.sum())
    out = {k: v / count for k, v in sums.items()}
    out["cost"] = out["next_token_loss"] - out.pop("w0_next_token_loss")
    out["perplexity_increase"] = math.exp(out["cost"]) - 1
    out["tokens"] = count
    return out


@torch.no_grad()
def next_state_losses(model, dynamics, rows: torch.Tensor, horizon: int, autocast, device, micro: int = 32) -> dict:
    """The dynamics model's next-state error and KL on packed rows (averaged over the horizon), as in training."""
    sums = defaultdict(float)
    n = 0
    for i in range(0, len(rows), micro):
        ids = rows[i:i + micro].to(device)
        hidden, embeds, _ = run_packed(model, ids, autocast)
        with autocast():
            _, mse, kl, _ = nextlat_losses(hidden, embeds, ids[:, 1:], document_starts(ids), model.get_output_embeddings(),
                                           dynamics, horizon=horizon, detach_input=True, compute_ntp=False,
                                           target_mask=context_mask(ids))
        sums["next_state_error"] += float(mse) / horizon
        sums["next_state_kl"] += float(kl) / horizon
        n += 1
    return {k: v / n for k, v in sums.items()} | {"horizon": horizon}


def documents(path, n: int) -> list:
    """The first n documents of a Manhattan token file."""
    tokens = _load_data_shard(Path(path)).numpy()
    docs = split_documents(tokens)[:n]
    return [tokens[s:e].astype(np.int64).tolist() for s, e in docs]

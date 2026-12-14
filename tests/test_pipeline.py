"""
End-to-end smoke test of the reproduction pipeline, on CPU: the tiny random Llama of
scripts/make_tiny_model.py and generated shards in NextLat's .bin format. It runs every training
configuration behind the paper (W0, the three Stage 1 arms, the matched-budget continuation, the
pilot options of Tables 7 and 10, EAGLE's head on W0 and on the merged NextLat model) through
scripts/train.py with the real configs/*.yaml, then every analysis script on their outputs with
the same command lines as the Slurm runs, scaled down. Left out: pretokenize.py and the lm-eval
benchmarks, which download data; tests/test_edits.py covers benchmarks.py's model specs.
"""

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
TINY = ROOT / "data" / "tiny-llama"
EOS = 50256
BLOCK = 64

pytestmark = pytest.mark.skipif(not TINY.exists(), reason="run scripts/make_tiny_model.py first")


def write_shard(path: Path, n_tokens: int, rng: np.random.Generator) -> None:
    """NextLat's shard format: a 256 x int32 header (magic, version, token count), then uint16 tokens;
    documents of 24-64 tokens, each followed by EOS."""
    tokens = []
    while len(tokens) < n_tokens:
        tokens.extend(rng.integers(0, EOS, size=int(rng.integers(24, 65))).tolist() + [EOS])
    header = np.zeros(256, dtype=np.int32)
    header[:3] = (20240520, 1, len(tokens))
    path.write_bytes(header.tobytes() + np.asarray(tokens, dtype=np.uint16).tobytes())


def run(script: str, *args) -> str:
    env = {**os.environ, "WANDB_MODE": "disabled", "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"}
    out = subprocess.run([sys.executable, f"scripts/{script}.py", *map(str, args)], cwd=ROOT, env=env,
                         capture_output=True, text=True, timeout=900)
    assert out.returncode == 0, f"{script} {' '.join(map(str, args))}\n{out.stdout[-3000:]}\n{out.stderr[-3000:]}"
    return out.stdout


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("pipeline")
    data = tmp / "data"
    data.mkdir()
    rng = np.random.default_rng(0)
    write_shard(data / "fineweb_val_000000.bin", 20_000, rng)
    write_shard(data / "fineweb_train_000001.bin", 40_000, rng)
    val, train = data / "fineweb_val_000000.bin", data / "fineweb_train_000001.bin"
    common = [f"model.block_size={BLOCK}", f"data.fineweb_data_path={data}", "data.effective_batch_size=4",
              "data.gradient_accum_steps=2", "trainer.val_batches=2", "trainer.val_interval=2", "trainer.log_interval=1",
              "trainer.log_to_wandb=false", "trainer.accelerator=cpu", "trainer.precision=32-true",
              "lr_scheduler.warmup_iters=1", "lr_scheduler.warmdown_iters=1"]

    w0 = tmp / "w0"
    run("train", "configs/w0.yaml", f"model.base_model={TINY}", "trainer.train_batches=3", f"trainer.out_dir={w0}",
        f"trainer.reference_cache={tmp / 'ref' / 'original.pt'}", "trainer.gradient_checkpointing=false", *common)

    stage1 = [f"model.base_model={w0}", "trainer.train_batches=4", "trainer.checkpoint_interval=2",
              f"trainer.reference_cache={tmp / 'ref' / 'w0.pt'}", f"trainer.extra_val.part_a={val}", *common]
    out = {}

    def arm(name, *overrides):
        out[name] = tmp / "stage1" / name
        run("train", "configs/stage1.yaml", *stage1, f"trainer.out_dir={out[name]}", f"trainer.experiment_name={name}", *overrides)

    # the three arms (Table 1) and the matched-budget continuation (Table 2), as in the README
    arm("control", "model.nextlat.mode=shadow", "trainer.gradient_checkpointing=false")
    arm("frozen", "model.nextlat.mode=frozen", "model.use_lora=false")
    warm = f"model.nextlat.init_dynamics={out['frozen'] / 'dynamics.pt'}"
    arm("nextlat", "model.nextlat.mode=nextlat", warm, "trainer.gradient_checkpointing=false")
    arm("frozen-continued", "model.nextlat.mode=frozen", "model.use_lora=false", warm, "trainer.gradient_checkpointing=false")
    arm("control-seed2", "model.nextlat.mode=shadow", "seed=2", "data.order_seed=2", "trainer.gradient_checkpointing=false")
    # pilot options (Tables 7 and 10): cold start with the adapter's own learning rate, readout
    # protection with a smaller loss weight, NextLat at one and at several lower layers after an
    # f_psi warm-up, and full fine-tuning with NextLat
    arm("cold-lr", "model.nextlat.mode=nextlat", "optimizer.learning_rate=5e-5", "model.nextlat.dynamics_lr=2e-4")
    arm("readout-lambda", "model.nextlat.mode=nextlat", warm, "model.nextlat.readout_protect=8",
        "model.nextlat.lambda_mse=0.1", "model.nextlat.lambda_kl=0.1")
    arm("layer1", "model.nextlat.mode=nextlat", "model.nextlat.layer=1", "model.nextlat.dynamics_warmup_steps=2")
    arm("layers", "model.nextlat.mode=nextlat", "model.nextlat.layer=[1,2]", "model.nextlat.dynamics_warmup_steps=2")
    arm("full-ft", "model.nextlat.mode=nextlat", warm, "model.use_lora=false")
    # EAGLE's head (submit_eagle.sh): on W0, and on the NextLat model merged in float32
    eagle = ["model.nextlat.mode=frozen", "model.use_lora=false", "trainer.gradient_checkpointing=false",
             "model.nextlat.drafter=eagle", "model.nextlat.lambda_kl=0.1"]
    arm("eagle-w0", *eagle)
    merged = tmp / "merged"
    run("merge_adapter", "--original", w0, "--tuned", out["nextlat"], "--out", merged, "--device", "cpu")
    arm("eagle-nextlat", *eagle, f"model.base_model={merged}", "trainer.save_reference_outputs=false",
        "trainer.report_reference_kl=false")
    return {"tmp": tmp, "data": data, "val": val, "train": train, "w0": w0, "analysis": tmp / "analysis", **out}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def last_val(run_dir: Path) -> dict:
    """The last validation row of a run's CSV log."""
    (metrics,) = run_dir.glob("logs/*/version_*/metrics.csv")
    rows = [r for r in csv.DictReader(metrics.open()) if r.get("val/next_token_loss")]
    return rows[-1]


def test_training_outputs(pipeline):
    p = pipeline
    assert (p["w0"] / "config.json").exists() and (p["w0"] / "tokenizer.json").exists()  # a full float32 model
    for arm in ("control", "nextlat", "cold-lr", "readout-lambda", "layer1", "layers", "control-seed2"):
        assert (p[arm] / "adapter_model.safetensors").exists() and (p[arm] / "dynamics.pt").exists(), arm
        assert (p[arm] / "step-000002" / "dynamics.pt").exists(), arm  # snapshots for the emergence figure
    for arm in ("frozen", "frozen-continued", "eagle-w0", "eagle-nextlat"):
        assert (p[arm] / "dynamics.pt").exists() and not (p[arm] / "adapter_model.safetensors").exists(), arm
    assert (p["full-ft"] / "config.json").exists()
    assert (p["tmp"] / "ref" / "original.pt").exists() and (p["tmp"] / "ref" / "w0.pt").exists()

    # what the arms log (Tables 1-2, 10): next-state error and KL, KL from W0, rank, Part A loss
    for arm in ("control", "nextlat", "frozen"):
        row = last_val(p[arm])
        for key in ("val/mse_loss", "val/kl_loss", "val/kl_from_ref", "val/hidden_effective_rank", "val_part_a/next_token_loss"):
            assert row[key] != "", (arm, key)
    assert float(last_val(p["frozen"])["val/kl_from_ref"]) == 0.0  # the frozen arm never changes W0
    assert "val/mse_loss_layer1" in last_val(p["layers"])  # per-layer losses with several layers
    assert "readout_grad_frac" in open(next(p["readout-lambda"].glob("logs/*/version_*/metrics.csv"))).readline()


def test_analyze(pipeline):
    p = pipeline
    common = ["--splits", f"val={p['val']}", f"part_b={p['train']}", "--rows", 4, "--block-size", BLOCK,
              "--micro-batch", 2, "--k", 4, "--output-dir", p["analysis"], "--device", "cpu"]
    run("analyze", "--original", TINY, "--tuned", p["w0"], "--name", "w0", *common)
    run("analyze", "--original", p["w0"], "--tuned", p["nextlat"] / "step-000002", "--name", "nextlat-2", *common)
    report = read_json(p["analysis"] / "nextlat-2.json")
    per_matrix = report["weights"]["per_matrix"]
    assert len([n for n in per_matrix if "layers" in n]) == 2 * 7  # every adapted matrix of the tiny model
    assert {"max_cos_left", "max_cos_right", "delta_stable_rank"} <= set(next(iter(per_matrix.values())))
    assert set(report["splits"]) == {"val", "part_b"} and report["outputs"]["by_position"]


def test_intervene(pipeline):
    p = pipeline
    common = ["--original", p["w0"], "--tuned", p["nextlat"], "--name", "nextlat", "--val", p["val"], "--rows", 4,
              "--block-size", BLOCK, "--micro-batch", 2, "--k", 4, "--eps", 0.5, 0.99, "--output-dir", p["analysis"], "--device", "cpu"]
    run("intervene", *common)
    run("intervene", *common, "--remove", "update")
    for suffix in ("", "-update"):
        report = read_json(p["analysis"] / f"nextlat-intervene{suffix}.json")
        labels = list(report["results"])
        assert labels[:2] == ["starting model", "fine-tuned"] and labels[-1] == "update halved"
        assert any(label.startswith("intruders removed (eps 0.99") for label in labels)
        assert report["results"]["starting model"]["kl_from_ref"] == 0.0


def test_tradeoff(pipeline):
    p = pipeline
    common = ["--original", p["w0"], "--tuned", p["nextlat"], "--name", "nextlat", "--val", p["val"], "--train", p["train"],
              "--rows", 4, "--block-size", BLOCK, "--micro-batch", 2, "--k", 4, "--eps", 0.99, "--alphas", 0, 0.5, 1,
              "--output-dir", p["analysis"], "--device", "cpu"]
    run("tradeoff", *common)
    run("tradeoff", *common, "--refit-steps", 2, "--refit-rows", 2)
    for name in ("nextlat-tradeoff.json", "nextlat-tradeoff-refit2.json"):
        results = read_json(p["analysis"] / name)["results"]
        uniform = {r["alpha"]: r for r in results if r["family"] == "uniform"}
        assert set(uniform) == {0.0, 0.5, 1.0} and abs(uniform[0.0]["cost"]) < 1e-9 and abs(uniform[1.0]["cost_share"] - 1) < 1e-9
        assert {r["alpha"] for r in results if r["family"] == "intruder-preserving"} == {0.0, 0.5}


def test_temperature_and_subspace(pipeline):
    p = pipeline
    run("temperature", "--original", p["w0"], "--models", f"nextlat={p['nextlat']}", f"half={p['nextlat']}@0.5",
        "--name", "stage1", "--val", p["val"], "--rows", 4, "--block-size", BLOCK, "--micro-batch", 2, "--t-steps", 5,
        "--output-dir", p["analysis"], "--device", "cpu")
    results = read_json(p["analysis"] / "stage1-temperature.json")["results"]
    assert set(results) == {"starting model", "nextlat", "half"} and results["half"]["alpha"] == 0.5
    run("subspace", "--original", p["w0"], "--models", f"nextlat={p['nextlat']}", f"control={p['control']}",
        "--name", "stage1", "--k", 4, "--m", 2, 4, "--eps", 0.5, 0.99, "--show-eps", 0.99,
        "--output-dir", p["analysis"], "--device", "cpu")
    assert set(read_json(p["analysis"] / "stage1-subspace.json")["models"]) == {"nextlat", "control"}


def test_speculative_decoding_is_lossless(pipeline):
    p = pipeline
    run("speculative", "--original", p["w0"], "--models", f"frozen={p['frozen']}", f"control={p['control']}",
        f"nextlat={p['nextlat']}", f"half={p['nextlat']}@0.5", f"frozen-continued={p['frozen-continued']}",
        f"eagle-w0={p['eagle-w0']}", f"eagle-nextlat={p['nextlat']}+{p['eagle-nextlat']}",
        "--name", "stage1", "--val", p["val"], "--prompts", 2, "--prompt-tokens", 16, "--new-tokens", 8, "--gamma", 3,
        "--check-exact", 2, "--output-dir", p["analysis"], "--device", "cpu")
    results = read_json(p["analysis"] / "stage1-speculative.json")["results"]
    for name, r in results.items():
        assert r["exact_match_with_greedy"] == [1.0, 1.0], name  # drafts never change the greedy output
        assert r["acceptance_by_pos"][0] == 1.0, name  # position 1 is the model's own token
    assert results["eagle-w0"]["drafter"] == results["eagle-nextlat"]["drafter"] == "eagle"
    assert results["nextlat"]["drafter"] == "f_psi"


def test_learn_alpha(pipeline):
    p = pipeline
    common = ["--original", p["w0"], "--tuned", p["nextlat"], "--name", "nextlat", "--mus", 1, "--uniform", 0, 1,
              "--steps", 2, "--rows-per-step", 1, "--train", p["train"], "--val", p["val"], "--rows", 4,
              "--block-size", BLOCK, "--micro-batch", 2, "--output-dir", p["analysis"], "--device", "cpu"]
    run("learn_alpha", *common)
    run("learn_alpha", *common, "--refit-steps", 1, "--refit-rows", 1)
    for name in ("nextlat-learned-alpha.json", "nextlat-learned-alpha-refit1.json"):
        report = read_json(p["analysis"] / name)
        (learned,) = report["learned"]
        assert len(learned["alphas"]) == 2 * 7 and all(0 <= a <= 1 for a in learned["alphas"].values())
        assert "gain_f_psi_kl_at_same_cost" in learned


def test_check_data(pipeline):
    assert "all checks passed" in run("check_data", pipeline["data"], "--seq_len", BLOCK, "--tokenizer", TINY)

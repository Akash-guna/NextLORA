"""
The Slurm chain of the Manhattan extension, against fake Slurm commands: slurm/watch_jobs.sh (ported
from distilling-wm, with its tests), the preflight of slurm/train.sbatch, the dependencies
slurm/submit_manhattan.sh wires, and the pilot gate (scripts/manhattan_gate.py).
"""

import csv
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def stub(bin_dir: Path, **bodies):
    bin_dir.mkdir(parents=True, exist_ok=True)
    for name, body in bodies.items():
        (bin_dir / name).write_text(f"#!/usr/bin/env bash\n{body}\n")
        (bin_dir / name).chmod(0o755)


# ---------------------------------------------------------------------------------------------
# slurm/watch_jobs.sh
# ---------------------------------------------------------------------------------------------

def fake_slurm(bin_dir: Path, squeue: str, sacct_failed: str, sacct_cancelled: str = "", show: str = ""):
    calls = bin_dir / "calls.txt"
    stub(bin_dir,
         squeue=f"cat <<'X'\n{squeue}\nX",
         # the failed-jobs query asks for -s F,NF,BF, the dependents query for -s CA
         sacct=f"case \"$*\" in *\"-s CA\"*) cat <<'X'\n{sacct_cancelled}\nX\n;; *) cat <<'X'\n{sacct_failed}\nX\n;; esac",
         scontrol=f'echo "scontrol $*" >> {calls}\n[ "$1" = show ] && cat <<\'X\'\n{show}\nX\nexit 0')
    return calls


def watch(tmp_path, bin_dir, *args):
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "USER": "me",
           "WATCH_LOGDIR": str(tmp_path / "logs"), "CF_MIN": "20", "MAX_TRIES": "2"}
    return subprocess.run(["bash", str(ROOT / "slurm/watch_jobs.sh"), "--once", *args], cwd=tmp_path, env=env,
                          capture_output=True, text=True, check=True)


@pytest.fixture
def logs(tmp_path):
    d = tmp_path / "logs"
    (d / "preflight").mkdir(parents=True)
    (d / "eval-manhattan-w0-201.out").write_text("job 201\nnvidia-smi: error\nPREFLIGHT FAILED on gpu7\n")
    (d / "manhattan-nextlat-s1234-202.out").write_text("job 202\nPREFLIGHT OK on gpu3\nTraceback: KeyError\n")
    (d / "preflight" / "104.failed").write_text("2026-12-22T10:00:00 gpu7 nvidia-smi failed\n")
    return d


def test_watch_jobs_once(tmp_path, logs):
    calls = fake_slurm(
        tmp_path / "bin",
        squeue="\n".join([
            "101|manhattan-gate|PENDING|0:00|launch failed requeued held",
            "102|manhattan-frozen|CONFIGURING|25:03|None",
            "103|manhattan-control-s1234|CONFIGURING|3:10|None",
            "104|manhattan-nextlat-s1234|PENDING|0:00|BeginTime",
            "105|eval-manhattan-w0|RUNNING|1:02:03|None",
        ]),
        sacct_failed="\n".join([
            "201|eval-manhattan-w0|FAILED|00:00:40|gpu7|2026-12-22T10:01:00",
            "202|manhattan-nextlat-s1234|FAILED|00:12:00|gpu3|2026-12-22T10:02:00",
        ]),
        sacct_cancelled="301|manhattan-gate",
        show="JobId=301 Dependency=afterok:201(failed) ExcNodeList=(null)",
    )
    watch(tmp_path, tmp_path / "bin")
    c = calls.read_text()
    assert "scontrol release 101" in c  # held after a launch failure
    assert "scontrol requeue 102" in c and "requeue 103" not in c  # 25 min in CF vs 3 min
    assert "scontrol update jobid=104 ExcNodeList=gpu7" in c  # steered off the failing node
    assert "requeue 105" not in c  # running: left alone
    assert "scontrol requeue 201" in c  # died before preflight passed
    assert "requeue 202" not in c  # a real error after it started
    log = (logs / "watch.log").read_text()
    assert "202 (manhattan-nextlat-s1234" in log and "real error" in log
    assert "resubmit: 301(manhattan-gate)" in log

    calls.write_text("")  # second pass: nothing new; tries are capped
    watch(tmp_path, tmp_path / "bin")
    c = calls.read_text()
    assert "requeue 201" not in c and "update jobid=104" not in c
    assert "scontrol requeue 102" in c and "release 101" in c
    calls.write_text("")
    watch(tmp_path, tmp_path / "bin")
    assert "requeue 102" not in calls.read_text()
    assert "GIVE UP 102" in (logs / "watch.log").read_text()


def test_watch_jobs_dry_run_changes_nothing(tmp_path, logs):
    calls = fake_slurm(tmp_path / "bin", squeue="102|manhattan-frozen|CONFIGURING|1-00:00:00|None",
                       sacct_failed="201|eval-manhattan-w0|FAILED|00:00:40|gpu7|2026-12-22T10:01:00")
    watch(tmp_path, tmp_path / "bin", "--dry-run")
    c = calls.read_text() if calls.exists() else ""
    assert "requeue" not in c and "release" not in c
    assert "DRY-RUN 102" in (logs / "watch.log").read_text()


# ---------------------------------------------------------------------------------------------
# the preflight of slurm/train.sbatch
# ---------------------------------------------------------------------------------------------

def run_train_job(tmp_path, restart_count: int, gpu_ok: bool):
    repo = tmp_path / "repo"
    (repo / "slurm").mkdir(parents=True)
    (repo / "logs").mkdir()
    for f in ("train.sbatch", "preflight.sh"):
        (repo / "slurm" / f).write_text((ROOT / "slurm" / f).read_text())
    b = tmp_path / "bin"
    calls = b / "calls.txt"
    stub(b,
         **{"nvidia-smi": "exit 0" if gpu_ok else "exit 9",
            # uv run python -c <cuda check> in the preflight, uv run python scripts/train.py ... for the run
            "uv": f'if [[ "$*" == *"-c"* ]]; then exit {0 if gpu_ok else 3}; fi; echo "RAN $*"',
            "scontrol": f'echo "scontrol $*" >> {calls}', "sleep": "exit 0", "git": "exit 0",
            "timeout": 'shift; exec "$@"'})
    # HOME: the job puts ~/.local/bin (the real uv) first on PATH
    env = {**os.environ, "PATH": f"{b}:{os.environ['PATH']}", "HOME": str(tmp_path), "SLURM_SUBMIT_DIR": str(repo), "SLURM_JOB_ID": "77",
           "SLURM_JOB_NAME": "manhattan-frozen", "SLURM_RESTART_COUNT": str(restart_count), "NL_MAX_REQUEUE": "2"}
    r = subprocess.run(["bash", "slurm/train.sbatch", "configs/manhattan.yaml", "seed=1"], cwd=repo, env=env,
                       capture_output=True, text=True)
    return r, (calls.read_text() if calls.exists() else ""), repo


def test_train_job_preflight_requeues_then_gives_up(tmp_path):
    r, calls, repo = run_train_job(tmp_path, restart_count=0, gpu_ok=False)
    assert r.returncode == 1 and "PREFLIGHT FAILED" in r.stderr
    assert "scontrol requeue 77" in calls  # same job id: dependents stay intact
    assert "nvidia-smi failed" in (repo / "logs/preflight/77.failed").read_text()
    r, calls, _ = run_train_job(tmp_path / "b", restart_count=2, gpu_ok=False)
    assert r.returncode == 1 and "requeue" not in calls  # NL_MAX_REQUEUE reached: a plain failure
    r, calls, _ = run_train_job(tmp_path / "c", restart_count=0, gpu_ok=True)
    assert r.returncode == 0 and "PREFLIGHT OK" in r.stdout
    assert "RAN run python scripts/train.py configs/manhattan.yaml seed=1" in r.stdout


CPU_JOBS = ("manhattan_prepare.sbatch", "manhattan_gate.sbatch", "backup_pack.sbatch")


def test_only_gpu_work_asks_for_a_gpu():
    """The cluster cancels GPU jobs that leave their GPU idle: downloads, conversion, the gate and the
    backup go to the CPU partition; training and evaluation keep their GPU."""
    for name in CPU_JOBS:
        text = (ROOT / "slurm" / name).read_text()
        assert "--partition=n2c48m24" in text and "--gres=gpu" not in text, name
        assert "NL_DEVICE=cpu source slurm/preflight.sh" in text, name
    for name in ("train.sbatch", "manhattan_eval.sbatch"):
        text = (ROOT / "slurm" / name).read_text()
        assert "--partition=c12m85-a100-1" in text and "--gres=gpu:1" in text, name


def test_cpu_job_preflight_never_touches_a_gpu(tmp_path):
    repo = tmp_path / "repo"
    (repo / "slurm").mkdir(parents=True)
    (repo / "logs").mkdir()
    for f in ("manhattan_gate.sbatch", "preflight.sh"):
        (repo / "slurm" / f).write_text((ROOT / "slurm" / f).read_text())
    b = tmp_path / "bin"
    calls = b / "calls.txt"
    stub(b, **{"nvidia-smi": f'echo nvidia-smi >> {calls}; exit 9', "uv": f'echo "uv $*" >> {calls}',
               "scontrol": f'echo "scontrol $*" >> {calls}', "git": "exit 0", "timeout": 'shift; exec "$@"'})
    env = {**os.environ, "PATH": f"{b}:{os.environ['PATH']}", "HOME": str(tmp_path), "SLURM_SUBMIT_DIR": str(repo),
           "SLURM_JOB_ID": "78", "SLURM_JOB_NAME": "manhattan-gate"}
    r = subprocess.run(["bash", "slurm/manhattan_gate.sbatch"], cwd=repo, env=env, capture_output=True, text=True)
    c = calls.read_text()
    assert r.returncode == 0 and "PREFLIGHT OK" in r.stdout, r.stdout + r.stderr
    assert "nvidia-smi" not in c and "scontrol" not in c
    assert "uv run python -c import torch" in c and "uv run python scripts/manhattan_gate.py" in c


# ---------------------------------------------------------------------------------------------
# slurm/submit_manhattan.sh
# ---------------------------------------------------------------------------------------------

def submit(tmp_path, mode: str):
    """Run the submit script with a fake sbatch that hands out job ids 1, 2, ...; returns {name: (id, args)}."""
    b = tmp_path / "bin"
    log = b / "sbatch.txt"
    stub(b, sbatch=f'n=$(( $(wc -l < {log} 2>/dev/null || echo 0) + 1 )); echo "$n $*" >> {log}; echo "$n"',
         squeue="exit 0")
    env = {**os.environ, "PATH": f"{b}:{os.environ['PATH']}", "USER": "me"}
    r = subprocess.run(["bash", "slurm/submit_manhattan.sh", mode], cwd=ROOT, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    jobs = {}
    for line in log.read_text().splitlines():
        n, args = line.split(" ", 1)
        name = re.search(r"-J (\S+)", args).group(1)
        dep = re.search(r"--dependency=afterok:(\S+)", args)
        jobs[name] = (n, set(dep.group(1).split(":")) if dep else set(), args)
    return jobs


@pytest.mark.skipif((ROOT / "output/manhattan/w0").exists(), reason="a real W0 here skips the prepare job")
def test_submit_all_wires_pilot_gate_and_full(tmp_path):
    jobs = submit(tmp_path, "all")
    id_ = {name: j[0] for name, j in jobs.items()}
    dep = {name: j[1] for name, j in jobs.items()}
    assert dep["manhattan-prepare"] == set()
    assert dep["manhattan-pilot-frozen"] == {id_["manhattan-prepare"]}
    for arm in ("manhattan-pilot-control-s1234", "manhattan-pilot-nextlat-s1234", "eval-manhattan-pilot-w0"):
        assert dep[arm] == {id_["manhattan-pilot-frozen"]}  # the frozen arm builds the reference cache first
    assert dep["manhattan-gate"] == {id_[n] for n in ("manhattan-pilot-frozen", "eval-manhattan-pilot-w0",
                                                      "manhattan-pilot-control-s1234", "manhattan-pilot-nextlat-s1234")}
    assert dep["manhattan-frozen"] == {id_["manhattan-gate"]}  # a failed gate cancels the full chain
    assert dep["eval-manhattan-nextlat-s1234-a0.25"] == {id_["manhattan-nextlat-s1234"]}
    assert "trainer.train_batches=229" in jobs["manhattan-pilot-nextlat-s1234"][2]
    assert "trainer.train_batches" not in jobs["manhattan-nextlat-s1234"][2]
    assert "init_dynamics=output/manhattan/manhattan-frozen-seed1234/dynamics.pt" in jobs["manhattan-nextlat-s1234"][2]
    assert len(jobs) == 16


# ---------------------------------------------------------------------------------------------
# scripts/manhattan_gate.py
# ---------------------------------------------------------------------------------------------

def write_pilot(tmp, next_token_test=0.99, tps=12000.0, mem=30.0, nan=False):
    for arm in ("frozen", "control", "nextlat"):
        d = tmp / "output" / f"manhattan-pilot-{arm}-seed1234" / "logs" / "run" / "version_0"
        d.mkdir(parents=True)
        keys = ["step", "loss", "next_token_loss", "mse_loss", "kl_loss", "tokens_per_sec", "peak_mem_gb",
                "val/next_token_loss", "val/mse_loss", "val/kl_loss"]
        mse = {"frozen": 0.5, "control": 0.5, "nextlat": 0.3}[arm]
        ntl = {"frozen": 1.0, "control": 1.0, "nextlat": 1.05}[arm]
        rows = [{"step": 0, "val/next_token_loss": 1.0, "val/mse_loss": 0.6, "val/kl_loss": 1.0},
                {"step": 10, "loss": "nan" if nan else 1.2, "next_token_loss": 1.0, "mse_loss": mse, "kl_loss": 0.5,
                 "tokens_per_sec": tps * (2 if arm == "frozen" else 1), "peak_mem_gb": mem},
                {"step": 229, "val/next_token_loss": ntl, "val/mse_loss": mse, "val/kl_loss": 0.4}]
        with open(d / "metrics.csv", "w", newline="") as f:
            w = csv.DictWriter(f, keys)
            w.writeheader()
            w.writerows(rows)
    (tmp / "analysis").mkdir(exist_ok=True)
    (tmp / "analysis" / "manhattan-pilot-w0.json").write_text(json.dumps({"results": {"next_token_test": {"mean": next_token_test}}}))


def gate(tmp):
    r = subprocess.run([sys.executable, "scripts/manhattan_gate.py", "--outputs", str(tmp / "output"),
                        "--analysis", str(tmp / "analysis")], cwd=ROOT, capture_output=True, text=True)
    return r, json.loads((tmp / "analysis" / "manhattan-pilot-gate.json").read_text())


@pytest.mark.parametrize("bad, expected", [
    ({}, None),
    ({"next_token_test": 0.4}, "next-token test"),
    ({"tps": 3000.0}, "over its 10 h limit"),
    ({"mem": 39.5}, "peak memory"),
    ({"nan": True}, "non-finite"),
])
def test_gate(tmp_path, bad, expected):
    write_pilot(tmp_path, **bad)
    r, report = gate(tmp_path)
    if expected is None:
        assert r.returncode == 0 and report["passed"], r.stderr
        signs = report["signs"]
        assert signs["next_state_error_nextlat_vs_frozen"] == [0.3, 0.5]
        assert abs(signs["cost_nextlat_minus_control_nats"] - 0.05) < 1e-9
    else:
        assert r.returncode == 1 and not report["passed"]
        assert any(expected in p for p in report["problems"]), report["problems"]

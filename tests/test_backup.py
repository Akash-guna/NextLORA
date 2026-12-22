"""scripts/backup_box.sh on a fake repo: what it packs and leaves out, that every archive restores
byte for byte from its pieces, that a second run skips packed archives, and the upload's rclone calls."""

import hashlib
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def tree_digest(folder: Path) -> dict:
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob("*")) if p.is_file()}


@pytest.fixture
def repo(tmp_path):
    repo, outside = tmp_path / "repo", tmp_path / "scratch"
    rng = __import__("random").Random(0)

    def blob(path: Path, n: int):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(bytes(rng.getrandbits(8) for _ in range(n)))  # random: does not compress

    blob(outside / "w0" / "model.safetensors", 9000)  # output/w0 is a symlink to scratch
    blob(repo / "output/stage1/stage1-control-seed1234/adapter_model.safetensors", 3000)
    blob(repo / "output/stage1/stage1-control-seed1234/step-000229/dynamics.pt", 2000)
    blob(repo / "output/stage1/pilot-frozen-seed1234/dynamics.pt", 1500)
    blob(repo / "output/merged/stage1-nextlat-warm-seed1234/model.safetensors", 5000)  # rebuilt: left out
    blob(repo / "output/ref_cache/w0-val4-bs128.pt", 500)  # rebuilt: left out
    blob(outside / "data/fineweb/part_b/fineweb_train_000001.bin", 4000)  # data/ is a symlink to scratch
    blob(repo / "logs/stage1-control-21082.out", 100)
    blob(repo / "artifacts/analysis/w0.json", 100)
    (repo / "output/w0").symlink_to(outside / "w0")
    (repo / "data").symlink_to(outside / "data")
    (repo / "scripts").mkdir()
    (repo / "scripts/backup_box.sh").write_text((ROOT / "scripts/backup_box.sh").read_text())
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    return repo


def run(repo, tmp_path, *args, path_prefix=None):
    env = {**os.environ, "STAGING": str(tmp_path / "staging"), "PART_SIZE": "4k", "HOME": str(tmp_path / "home"),
           "REMOTE": "box:NextLORA-backup"}
    if path_prefix:
        env["PATH"] = f"{path_prefix}:{env['PATH']}"
    return subprocess.run(["bash", "scripts/backup_box.sh", *args], cwd=repo, env=env, capture_output=True, text=True)


def test_pack_restores_everything_and_skips_what_runs_rebuild(repo, tmp_path):
    listed = run(repo, tmp_path, "list")
    assert listed.returncode == 0, listed.stderr
    assert "merged" not in listed.stdout and "ref_cache" not in listed.stdout

    packed = run(repo, tmp_path, "pack")
    assert packed.returncode == 0, packed.stderr
    staging = tmp_path / "staging"
    names = sorted(p.name.removesuffix(".done") for p in staging.glob("*.done"))
    assert names == ["data-fineweb", "logs-artifacts", "pilot-frozen-seed1234", "stage1-control-seed1234", "w0"]
    parts = sorted(staging.glob("w0.tar.*.part-*"))
    assert len(parts) >= 2  # 9 kB of random bytes in 4k pieces
    ext = parts[0].name.split(".part-")[0].removeprefix("w0.")

    # checksums verify, and each archive restores byte for byte
    sums = (staging / "SHA256SUMS").read_text().splitlines()
    for line in sums:
        digest, name = line.split()
        assert hashlib.sha256((staging / name).read_bytes()).hexdigest() == digest
    decompress = ["zstd", "-d", "-c"] if ext == "tar.zst" else ["gzip", "-d", "-c"]
    restored = tmp_path / "restored"
    restored.mkdir()
    for name in names:
        stream = b"".join(p.read_bytes() for p in sorted(staging.glob(f"{name}.{ext}.part-*")))
        tar = subprocess.run(decompress, input=stream, capture_output=True, check=True).stdout
        subprocess.run(["tar", "-xf", "-"], cwd=restored, input=tar, check=True)
    for folder in ("output/w0", "data/fineweb", "output/stage1", "logs", "artifacts"):
        assert tree_digest(restored / folder) == tree_digest(repo / folder), folder
    assert not (restored / "output/merged").exists() and not (restored / "output/ref_cache").exists()
    manifest = (staging / "MANIFEST.tsv").read_text()
    assert "stage1-control-seed1234\toutput/stage1/stage1-control-seed1234/" in manifest
    assert "cat backup/w0." in (staging / "RESTORE.md").read_text()

    before = {p: p.stat().st_mtime_ns for p in staging.glob("*.part-*")}
    again = run(repo, tmp_path, "pack")
    assert again.returncode == 0 and again.stdout.count("packed already") == len(names)
    assert {p: p.stat().st_mtime_ns for p in staging.glob("*.part-*")} == before


def test_upload_copies_finished_archives_and_checks_them(repo, tmp_path):
    assert run(repo, tmp_path, "pack").returncode == 0
    (tmp_path / "staging" / "half.tar.zst.part-000").write_bytes(b"x")  # an archive without .done: not uploaded
    fake = tmp_path / "bin"
    fake.mkdir()
    calls = tmp_path / "rclone-calls.txt"
    (fake / "rclone").write_text(
        f'#!/usr/bin/env bash\necho "$*" >> {calls}\n'
        f'if [ "$1" = listremotes ]; then echo "${{REMOTES-box:}}"; fi\n'
        f'for a in "$@"; do if [ "$prev" = --files-from ]; then cp "$a" {tmp_path}/files.txt; fi; prev=$a; done\n')
    (fake / "rclone").chmod(0o755)

    up = run(repo, tmp_path, "upload", path_prefix=fake)
    assert up.returncode == 0, up.stderr
    lines = calls.read_text().splitlines()
    assert any(l.startswith("copy ") and "box:NextLORA-backup" in l for l in lines)
    assert any(l.startswith("check ") and "--one-way" in l for l in lines)
    files = (tmp_path / "files.txt").read_text().split()
    assert "MANIFEST.tsv" in files and "SHA256SUMS" in files and "RESTORE.md" in files
    assert any(f.startswith("w0.tar.") for f in files) and not any(f.startswith("half.") for f in files)

    env_no_remote = dict(os.environ, REMOTES="")
    no_remote = subprocess.run(["bash", "scripts/backup_box.sh", "upload"], cwd=repo, capture_output=True, text=True,
                               env={**env_no_remote, "STAGING": str(tmp_path / "staging"), "HOME": str(tmp_path / "home"),
                                    "PATH": f"{fake}:{os.environ['PATH']}"})
    assert no_remote.returncode == 1 and 'rclone authorize "box"' in no_remote.stderr

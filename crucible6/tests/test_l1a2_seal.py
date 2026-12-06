"""L1-A2 sealing and scoring procedure (crucible6.evalx.l1a2_sealed / l1a2_scoring, scripts/l1a2_seal.py): everything
runs on TEST sets of a 12x12 config in temporary directories (never the registered sealed directory).

* a fresh salt per mint, seeds with the top bit set and a derivation distinct from L1-A's; mode 0700/0600; nothing
  secret printed or written to the shared pool cache; refuses to re-mint, to run with a *SALT* environment variable
  or while training processes are alive (unless explicitly allowed, recorded in the receipt);
* the scorer's loader rejects tampered pools, wrong commitments and loose permissions, and regenerates worlds;
* a dry-run scoring end to end on fake checkpoints: checkpoints verified against SHA256SUMS and the seal time.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("JAX_PLATFORMS", "cpu")

from crucible6.config import WorldConfig  # noqa: E402
from crucible6.env.pool import WorldPool  # noqa: E402
from crucible6.evalx import l1a2 as P  # noqa: E402
from crucible6.evalx import l1a2_sealed as S  # noqa: E402

CFG = WorldConfig(height=12, width=12, n_agents=2, n_sources=3)
ROOT = Path(__file__).resolve().parents[1]


def test_seed_derivation():
    a = S.derive_seeds("salt-a", 64)
    assert a == S.derive_seeds("salt-a", 64) and len(set(a)) == 64 and all(s >= 2 ** 31 for s in a)
    assert not set(a) & set(S.derive_seeds("salt-b", 64))
    assert S.derive_seeds("salt-a", 8) == a[:8]
    sys.path.insert(0, str(ROOT / "scripts"))
    import l1_common as C
    assert not set(a) & set(C.eval_seeds(64, salt="salt-a"))           # different prefix than L1-A's rule
    assert S.seed_commitment(a) == C.seed_commitment(a)                 # same commitment format as L1-A


@pytest.fixture()
def no_cache_writes(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("a sealed pool must never be written to a pool cache")
    monkeypatch.setattr(WorldPool, "_save", boom)


def mint_small(d, n=3, **kw):
    return S.mint(d, CFG, n, workers=1, allow_concurrent_training=True, **kw)


def test_mint_permissions_secrecy_and_single_use(tmp_path, monkeypatch, no_cache_writes):
    for k in S.salt_env_vars():
        monkeypatch.delenv(k)
    d = tmp_path / "sealed"
    rec = mint_small(d, exclude={"training": range(1_000_000, 1_000_512)})
    perms = S.permissions_report(d)
    assert perms["ok"] and perms["dir_mode"] == "0o700" and set(perms["files"].values()) == {"0o600"}
    salt = (d / "salt").read_text()
    man = json.loads((d / "pool.json").read_text())
    text = json.dumps(rec)
    assert len(salt) == 64 and salt not in text
    assert not any(str(s) in text for s in man["seeds_requested"] + man["seeds_used"])
    assert rec["sha256_commitment"] == S.seed_commitment(S.derive_seeds(salt, 3))
    assert rec["disjoint_from"]["training"]["overlap"] == 0
    with pytest.raises(S.SealError, match="already holds"):
        mint_small(d)
    d2 = tmp_path / "sealed2"
    mint_small(d2)
    assert (d2 / "salt").read_text() != salt                            # a fresh salt every mint


def test_mint_refusals(tmp_path, monkeypatch, no_cache_writes):
    monkeypatch.setenv("CRUCIBLE6_L1_EVAL_SALT", "x")
    with pytest.raises(S.SealError, match="salt-like"):
        mint_small(tmp_path / "a")
    monkeypatch.delenv("CRUCIBLE6_L1_EVAL_SALT")
    for k in S.salt_env_vars():
        monkeypatch.delenv(k)
    monkeypatch.setattr(S, "running_training_processes", lambda patterns=("l1_run.py",): [4242])
    with pytest.raises(S.SealError, match="training processes"):
        S.mint(tmp_path / "b", CFG, 2, workers=1)
    monkeypatch.setattr(S, "running_training_processes", lambda patterns=("l1_run.py",): [])
    with pytest.raises(S.SealError, match="overlap"):                   # an exclusion hit writes nothing
        S.mint(tmp_path / "c", CFG, 2, workers=1, exclude={"everything": range(2 ** 31, 2 ** 32)})
    assert not (tmp_path / "c" / "salt").exists()


def test_load_verified_roundtrip_and_tamper_detection(tmp_path, monkeypatch, no_cache_writes):
    for k in S.salt_env_vars():
        monkeypatch.delenv(k)
    d = tmp_path / "sealed"
    rec = mint_small(d, n=2)
    pool, rep = S.load_verified(d, CFG, registered_commitment=rec["sha256_commitment"], spot_check=-1)
    assert len(pool) == 2 and rep["spot_checked_worlds"] == 2
    with pytest.raises(S.SealError, match="registered commitment"):
        S.load_verified(d, CFG, registered_commitment="0" * 64, spot_check=0)
    with pytest.raises(S.SealError, match="config"):
        S.load_verified(d, WorldConfig(height=12, width=12, n_agents=3, n_sources=3), spot_check=0)
    os.chmod(d / "pool.npz", 0o644)
    with pytest.raises(S.SealError, match="permissions"):
        S.load_verified(d, CFG, spot_check=0)
    os.chmod(d / "pool.npz", 0o600)
    raw = bytearray((d / "pool.npz").read_bytes())
    raw[-30] ^= 1
    (d / "pool.npz").write_bytes(bytes(raw))
    with pytest.raises(S.SealError, match="content hash"):
        S.load_verified(d, CFG, spot_check=0)


def test_seal_script_prints_only_public_facts(tmp_path):
    d = tmp_path / "sealed"
    env = {k: v for k, v in os.environ.items() if "SALT" not in k.upper()}
    env.update(PYTHONPATH=f"{ROOT / 'src'}:{ROOT / 'scripts'}", CUDA_VISIBLE_DEVICES="")
    p = subprocess.run([sys.executable, str(ROOT / "scripts" / "l1a2_seal.py"), "--test-small", "2", "--sealed-dir",
                        str(d), "--workers", "1", "--shared-cache", "", "--allow-concurrent-training"],
                       capture_output=True, text=True, env=env, timeout=600)
    assert p.returncode == 0, p.stderr
    rec = json.loads(p.stdout)
    salt = (d / "salt").read_text()
    man = json.loads((d / "pool.json").read_text())
    for secret in [salt] + [str(s) for s in man["seeds_requested"] + man["seeds_used"]]:
        assert secret not in p.stdout and secret not in p.stderr
    assert rec["permissions"]["ok"] and "TEST" in rec and len(rec["sha256_commitment"]) == 64
    q = subprocess.run([sys.executable, str(ROOT / "scripts" / "l1a2_seal.py"), "--test-small", "2"],
                       capture_output=True, text=True, env=env, timeout=600)
    assert q.returncode != 0                                            # test mode never targets the real directory


def fake_runs(tmp_path, cfg, seeds, mtime):
    """L1-A-like run directories with initial-weight checkpoints and SHA256SUMS (dry-run scoring only)."""
    import hashlib
    from crucible6.learn import PPOHParams, PPORNN
    hp = PPOHParams(lr=3e-4, anneal_lr=True, anneal_updates=10, ent_coef=0.05, conv_channels=16)
    d = tmp_path / "run"
    lines = []
    for s in seeds:
        f = d / f"seed{s}" / "learner.msgpack"
        f.parent.mkdir(parents=True)
        f.write_bytes(PPORNN(cfg, s, hp=hp).save(PPORNN(cfg, s, hp=hp).init()))
        os.utime(f, (mtime, mtime))
        lines.append(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  seed{s}/learner.msgpack")
    (d / "manifest.json").write_text(json.dumps({"experiment": P.SUPERSEDES, "pilot": False, "commit": "test",
                                                 "config": json.loads(cfg.to_json()), "ppo": hp.to_dict(),
                                                 "learner_seeds": list(seeds), "run_id": "fake"}))
    (d / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    return d


def test_dry_run_scoring_end_to_end(tmp_path, monkeypatch, no_cache_writes):
    from crucible6.evalx import l1a2_scoring as SC
    for k in S.salt_env_vars():
        monkeypatch.delenv(k)
    run = fake_runs(tmp_path, CFG, (0, 1), time.time() - 3600)
    d = tmp_path / "sealed"
    mint_small(d, n=2)
    out = tmp_path / "out"
    res = SC.score(d, None, [run], out, cfg=CFG, seeds=(0, 1), episodes=1, spot_check=1, dry_run=True,
                   allow_running_training=True, expect_commit=None, log=lambda m: None)
    assert res["verdict"].startswith("DRY-RUN") and res["validity"]["valid"]
    assert set(res["decision"]["tests"]) == {"ep_net_chem_vs_random", "ep_net_chem_vs_frozen",
                                             "ep_net_chem_vs_wait_only", "ep_len_vs_wait_only"}
    assert res["arm_means"]["wait_only"]["ep_len"] == P.WAIT_SURVIVAL and res["arm_means"]["wait_only"]["ep_net_chem"] == 0
    assert not res["decision"]["tests"]["ep_len_vs_wait_only"]["pass"]  # untrained "checkpoints" cannot pass
    files = {p.name for p in out.rglob("*") if p.is_file()}
    assert {"manifest.json", "decision.json", "SHA256SUMS", "trained_seed0.npz", "wait_only_seed0.npz"} <= files
    man = json.loads((d / "pool.json").read_text())
    blob = (out / "manifest.json").read_text() + (out / "decision.json").read_text()
    assert not any(str(s) in blob for s in man["seeds_requested"])
    reg = tmp_path / "registry.json"
    reg.write_text(json.dumps({"experiments": [{"id": P.SUPERSEDES}]}))
    with pytest.raises(ValueError, match="not registered"):              # refuses without a registered entry
        SC.score(d, reg, [run], tmp_path / "o2", cfg=CFG, seeds=(0, 1),
                 allow_running_training=True, expect_commit=None, log=lambda m: None)


def test_checkpoint_checks(tmp_path):
    from crucible6.evalx import l1a2_scoring as SC
    now = time.time()
    run = fake_runs(tmp_path, CFG, (0, 1), now - 3600)
    sealed_at = time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime(now))
    paths, hp, rec = SC.checkpoints(CFG, [run], [0, 1], sealed_at, expect_commit=None)
    assert sorted(paths) == [0, 1] and len(rec[0]["sha256"]) == 64
    with pytest.raises(ValueError, match="no checkpoint"):
        SC.checkpoints(CFG, [run], [0, 1, 2], sealed_at, expect_commit=None)
    with pytest.raises(ValueError, match="trained at"):
        SC.checkpoints(CFG, [run], [0, 1], sealed_at)                      # commit must be L1-A's
    early = time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime(now - 7200))
    with pytest.raises(ValueError, match="not older than the sealed set"):
        SC.checkpoints(CFG, [run], [0, 1], early, expect_commit=None)
    f = run / "seed1" / "learner.msgpack"
    f.write_bytes(f.read_bytes() + b"x")
    with pytest.raises(ValueError, match="SHA256SUMS"):
        SC.checkpoints(CFG, [run], [0, 1], sealed_at, expect_commit=None)

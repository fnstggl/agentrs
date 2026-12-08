"""Sealed L2 evaluation pools (l2.sealed; contract v4 4.2 / 7.1; D6-74 (b)): split salts before training, a fresh seed
salt after training, SAME and NOVEL-PARAM pools generic over the M4 family configuration, 0700 / 0600, disjointness
from excluded sets and between splits, refusals that write nothing, and verified loading with regeneration. Every
test mints THROWAWAY salts in a temporary directory (never under /root/.crucible6_sealed); worlds are generated
without admission (admit=False, recorded) to keep the tests fast."""
import json
import os
import stat
import subprocess
import sys
import uuid

import numpy as np
import pytest

from crucible6.evalx.l2 import sealed as SE
from crucible6.gen import mechsplit
from crucible6.gen.families4 import family_config

N = {"SAME": 2, "NOVEL-PARAM": 2}


def _modes(d):
    return {f.name: stat.S_IMODE(f.stat().st_mode) for f in d.iterdir()}


@pytest.fixture(scope="module")
def minted(tmp_path_factory):
    root = tmp_path_factory.mktemp("sealed-l2")
    exp = "test-" + uuid.uuid4().hex[:8]
    cfg = family_config("M4-thermal")
    split_receipt = SE.init_splits(exp, root)
    receipt = SE.mint(exp, cfg, N, exclude={"training": [1, 2, 3]}, root=root, workers=1, admit=False,
                      allow_concurrent_training=True)
    return root, exp, cfg, split_receipt, receipt


def test_split_configs_are_the_novel_param_pair():
    cfg = family_config("M4-regulatory")
    c = SE.split_configs(cfg, "x1")
    assert c["SAME"] == c["train"]
    ids = SE.split_salt_ids("x1")
    assert not any(i.startswith("public:") for i in ids)
    assert c["train"].m4.mech_split == (mechsplit.MechSplit(ids[0], "A", "shape"), mechsplit.MechSplit(ids[1], "A",
                                                                                                         "exact"))
    assert c["NOVEL-PARAM"].m4.mech_split == (mechsplit.MechSplit(ids[0], "A", "shape"),
                                              mechsplit.MechSplit(ids[1], "B", "exact"))
    with pytest.raises(SE.SealError):
        SE.experiment_dir("../escape")


def test_mint_layout_permissions_and_public_receipt(minted):
    root, exp, cfg, split_receipt, receipt = minted
    d = SE.experiment_dir(exp, root)
    assert stat.S_IMODE(d.stat().st_mode) == 0o700
    assert set(_modes(d)) == {"split_salts.json", "splits.json", "salt", "pool_SAME.npz", "pool_NOVEL-PARAM.npz",
                              "pool.json", "receipt.json"}
    assert set(_modes(d).values()) == {0o600}
    salt = (d / "salt").read_bytes()
    splits = json.loads((d / "split_salts.json").read_bytes())
    public = json.dumps(receipt).encode() + json.dumps(split_receipt).encode()
    for secret in [salt] + [bytes.fromhex(v) for v in splits.values()] + [v.encode() for v in splits.values()]:
        assert secret not in public and secret not in (d / "pool.json").read_bytes()
    assert receipt["n_worlds"] == N and receipt["admit"] is False
    assert receipt["disjoint_from"]["training"] == {"n_seeds": 3, "overlap": 0}
    man = json.loads((d / "pool.json").read_bytes())
    for sp in N:
        assert all(s >= 2 ** 31 for s in man["seeds_requested"][sp])
        assert receipt["sha256_commitment"][sp] == SE.seed_commitment(man["seeds_requested"][sp])
    assert not set(man["seeds_used"]["SAME"]) & set(man["seeds_used"]["NOVEL-PARAM"])


def test_verified_load_regenerates_and_worlds_are_in_their_parts(minted):
    root, exp, cfg, _, receipt = minted
    pools, rep = SE.load_verified(exp, cfg, root, registered_commitments=receipt["sha256_commitment"],
                                  spot_check=-1)
    assert {sp: len(p) for sp, p in pools.items()} == N
    assert all(rep["splits"][sp]["spot_checked_worlds"] == N[sp] for sp in N)
    SE.register_splits(exp, root)
    cfgs = SE.split_configs(cfg, exp)
    for sp, pool in pools.items():
        assert all(mechsplit.violations(cfgs[sp], p) == [] for p in pool.params)
    # NOVEL-PARAM worlds keep the training shapes but lie in the other exact part: a world with any condition is
    # outside the training config (a world without conditions is in every part; the salts are fresh per run)
    for p in pools["NOVEL-PARAM"].params:
        assert bool(mechsplit.violations(cfgs["train"], p)) == bool(np.asarray(p["rx_cond"]).any())
    with pytest.raises(SE.SealError):
        SE.load_verified(exp, cfg, root, registered_commitments={"SAME": "0" * 64, "NOVEL-PARAM": "0" * 64},
                         spot_check=0)


def test_minted_once_and_tampering_is_detected(minted, tmp_path):
    root, exp, cfg, _, _ = minted
    with pytest.raises(SE.SealError):
        SE.mint(exp, cfg, N, root=root, workers=1, admit=False, allow_concurrent_training=True)
    with pytest.raises(SE.SealError):
        SE.init_splits(exp, root)
    # a copy with one pool byte changed fails verification
    import shutil
    root2 = tmp_path / "copy"
    shutil.copytree(SE.experiment_dir(exp, root), root2 / exp)
    os.chmod(root2 / exp, 0o700)
    f = root2 / exp / "pool_SAME.npz"
    b = bytearray(f.read_bytes())
    b[len(b) // 2] ^= 0xFF
    os.chmod(f, 0o600)
    f.write_bytes(bytes(b))
    with pytest.raises(SE.SealError):
        SE.load_verified(exp, cfg, root2, spot_check=0)
    os.chmod(root2 / exp / "salt", 0o644)
    with pytest.raises(SE.SealError):                                     # permissions are part of the check
        SE.load_verified(exp, cfg, root2, spot_check=0)


def test_refusals_write_nothing(tmp_path, monkeypatch):
    cfg = family_config("M4-thermal")
    root = tmp_path / "root"
    with pytest.raises(SE.SealError, match="split salts"):               # split salts come first (before training)
        SE.mint("e1", cfg, N, root=root, workers=1, admit=False, allow_concurrent_training=True)
    SE.init_splits("e1", root)
    d = SE.experiment_dir("e1", root)
    with pytest.raises(SE.SealError, match="overlap"):                    # every top-bit seed excluded
        SE.mint("e1", cfg, {"SAME": 1}, exclude={"dev": range(2 ** 31, 2 ** 32)}, root=root, workers=1, admit=False,
                allow_concurrent_training=True)
    assert sorted(f.name for f in d.iterdir()) == ["split_salts.json", "splits.json"]
    monkeypatch.setenv("SOME_SALT", "x")
    with pytest.raises(SE.SealError, match="salt-like"):
        SE.mint("e1", cfg, {"SAME": 1}, root=root, workers=1, admit=False, allow_concurrent_training=True)
    monkeypatch.delenv("SOME_SALT")
    marker = "l2-train-marker-" + uuid.uuid4().hex[:8]
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", marker])
    try:
        with pytest.raises(SE.SealError, match="training process"):       # a live training process
            SE.mint("e1", cfg, {"SAME": 1}, root=root, workers=1, admit=False, training_patterns=(marker,))
    finally:
        proc.kill()
        proc.wait()
    assert sorted(f.name for f in d.iterdir()) == ["split_salts.json", "splits.json"]


def test_other_sealed_sets_under_the_root_are_excluded(minted, tmp_path):
    root, exp, cfg, _, _ = minted
    other = SE.other_sealed_sets(root, "another")
    man = json.loads((SE.experiment_dir(exp, root) / "pool.json").read_bytes())
    assert other[f"sealed:{exp}"] == {int(s) for sp in N for k in ("seeds_requested", "seeds_used")
                                      for s in man[k][sp]}


def test_split_salts_reach_spawned_generation_workers(tmp_path):
    cfg = family_config("M4-thermal")
    SE.init_splits("w2", tmp_path)
    salts = json.loads((SE.experiment_dir("w2", tmp_path) / "split_salts.json").read_bytes())
    c = SE.split_configs(cfg, "w2")["NOVEL-PARAM"]
    seeds = [2 ** 31 + 11, 2 ** 31 + 12]
    two = SE.build_pool(c, seeds, salts, workers=2, admit=False)
    one = SE.build_pool(c, seeds, salts, workers=1, admit=False)
    for a, b in zip(two.params, one.params):
        assert all(np.array_equal(np.asarray(a[k]), np.asarray(b[k])) for k in a)


def test_a_training_store_serves_both_test_splits_of_its_family():
    from crucible6.evalx.l2 import store as ST
    cfg = family_config("M4-thermal")
    c = SE.split_configs(cfg, "s1")
    assert ST.cfg_sha256(c["train"]) == ST.cfg_sha256(c["NOVEL-PARAM"]) == ST.cfg_sha256(cfg)
    assert ST.cfg_sha256(family_config("M4-regulatory")) != ST.cfg_sha256(cfg)


def fast_generator(cfg, seed):
    """TEST ONLY 'admitted-world generator' (module:function form): the split-respecting seed walk, no admission."""
    p, s0, rep = SE._build_one((cfg.to_json(), seed, False, None))
    return p, s0, {"tries": rep["tries"]}, rep["seed_used"]


def test_a_named_world_generator_is_used_recorded_and_reverified(tmp_path):
    cfg = family_config("M4-thermal")
    SE.init_splits("g1", tmp_path)
    gen_name = f"{__name__}:fast_generator"
    rec = SE.mint("g1", cfg, {"SAME": 1, "NOVEL-PARAM": 1}, root=tmp_path, workers=1, admit=True,
                  allow_concurrent_training=True, generator=gen_name)
    assert rec["generator"] == gen_name and rec["generator_package_hash"] == SE.generator_hash(gen_name)
    pools, rep = SE.load_verified("g1", cfg, tmp_path, spot_check=-1)
    assert {sp: len(p) for sp, p in pools.items()} == {"SAME": 1, "NOVEL-PARAM": 1}
    with pytest.raises(SE.SealError):
        SE._generator("no_colon")

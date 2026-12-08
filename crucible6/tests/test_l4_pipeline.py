"""L4-T pipeline (scripts/l4_protocol.py, l4_seal.py, l4_target.py, l4_score.py; l1_run.py --shuffle-feedback and the
init-hash record; learn.train.shuffle_valid).

* SHUF: shuffle_valid permutes rewards among valid entries only and keeps their multiset; the PERM rule permutes every
  leaf with the declared generator; the decision rule (2 gating tests with Holm, paired per-seed rule, reported SHUF
  reading, AUC, L1REF transfer ratio) on synthetic scores;
* learner side: l4_target.py refuses while the sealed directory exists or a salt-like variable is set, never imports
  the sealing module, and the sealed set is 0700/0600; the seal refuses while training processes are alive;
* a toy-budget end-to-end: two l1_run.py source runs (normal and SHUF, level 0, recorded init hashes) -> every target
  arm (ptft, scratch, permft, shufft, l1ref) with milestone snapshots and an interrupted-and-resumed run that matches
  the uninterrupted one -> seal (after training) -> dry-run scoring -> decide; tampered sources are refused.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("JAX_PLATFORMS", "cpu")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import l4_protocol as L  # noqa: E402

from crucible6.evalx import l1a2_sealed as S  # noqa: E402

TOY_HP = {"n_steps": 8, "hidden": 16, "conv_channels": 4, "vec_hidden": 8}


# ------------------------------------------------------------------------------------------------ SHUF / PERM rules
def test_shuffle_valid_permutes_valid_entries_only():
    import jax
    import jax.numpy as jnp
    from crucible6.learn.train import shuffle_valid
    rng = np.random.default_rng(0)
    r = jnp.asarray(rng.normal(size=(16, 12)).astype(np.float32))
    v = jnp.asarray(rng.random((16, 12)) < 0.6)
    r = jnp.where(v, r, 0.0)
    out = np.asarray(shuffle_valid(r, v, jax.random.PRNGKey(3)))
    vv = np.asarray(v)
    assert np.all(out[~vv] == 0.0)
    assert np.allclose(np.sort(out[vv]), np.sort(np.asarray(r)[vv]))          # same multiset on the valid entries
    assert not np.allclose(out[vv], np.asarray(r)[vv])                         # but moved across agents and time
    again = np.asarray(shuffle_valid(r, v, jax.random.PRNGKey(3)))
    other = np.asarray(shuffle_valid(r, v, jax.random.PRNGKey(4)))
    assert np.array_equal(out, again) and not np.array_equal(out, other)


def test_perm_rule_permutes_every_leaf():
    import jax
    params = {"a": np.arange(12, dtype=np.float32).reshape(3, 4), "b": {"c": np.arange(5, dtype=np.float32)}}
    p = L.permuted(params, 21)
    leaves, pl = jax.tree_util.tree_leaves(params), jax.tree_util.tree_leaves(p)
    for i, (x, y) in enumerate(zip(leaves, pl)):
        assert y.shape == x.shape and np.array_equal(np.sort(y.ravel()), np.sort(x.ravel()))
        assert not np.array_equal(x, y)
        perm = np.random.default_rng(70_000 + 100 * 21 + i).permutation(x.size)
        assert np.array_equal(y.ravel(), x.ravel()[perm])
    assert L.params_sha256(L.permuted(params, 21)) == L.params_sha256(p) != L.params_sha256(L.permuted(params, 22))


def test_protocol_constants():
    from crucible6.evalx import l1a2 as P
    pr = L.protocol()
    assert L.protocol_sha256() == L.protocol_sha256() and len(L.protocol_sha256()) == 64
    assert pr["learner_seeds"] == [20, 21, 22, 23, 24] and pr["l1ref_seeds"] == [20, 21]
    assert L.TARGET_UPDATES * L.STEPS_PER_UPDATE == 5_242_880 and L.SOURCE_UPDATES * L.STEPS_PER_UPDATE == 50_135_040
    assert [t[1] for t in L.DECISION["tests"]] == ["scratch", "permft"] and L.DECISION["min_effect"]["ep_net_chem"] == 15
    # the validity survival bound uses L1-A2's default config: level 1 IS that config
    assert L.CFG.to_json() == P.CFG.to_json()
    assert L.SOURCE_CFG.basal_cost == P.CFG.basal_cost and L.SOURCE_CFG.agent_energy_init == P.CFG.agent_energy_init


def _scores(rng, delta_scratch, delta_perm, per_seed_shift=None, shuf=0.0, S_=5, W=128):
    base = rng.normal(20, 5, size=(1, W))
    sc = base + rng.normal(0, 3, size=(S_, W))
    pt = sc + delta_scratch + (0 if per_seed_shift is None else np.asarray(per_seed_shift)[:, None])
    chem = {"ptft": pt, "scratch": sc, "permft": sc + delta_scratch - delta_perm, "shufft": sc + shuf,
            "ptft_mid": pt - 5, "scratch_mid": sc - 5, "permft_mid": sc - 5, "shufft_mid": sc - 5,
            "zs_pt": sc - 10, "zs_perm": sc - 12, "zs_shuf": sc - 11, "frozen": sc - 15, "random": sc - 15,
            "wait_only": np.zeros((1, W)), "l1ref_5m": sc[:2] + 1, "l1ref_50m": sc[:2] + 2 * delta_scratch}
    lens = {k: np.abs(v) + 100 for k, v in chem.items()}
    so = {k: list(L.LEARNER_SEEDS) for k in chem}
    so["wait_only"], so["l1ref_5m"], so["l1ref_50m"] = [0], [20, 21], [20, 21]
    return {"ep_net_chem": chem, "ep_len": lens}, so


def test_decide_rule():
    rng = np.random.default_rng(1)
    dec = dict(L.DECISION, bootstrap_resamples=2000)
    sc, so = _scores(rng, 40.0, 40.0)
    d = L.decide(sc, so, dec)
    assert d["verdict"] == "PASS" and d["per_seed_rule"]["positive_seeds"] == 5
    assert set(d["tests"]) == {"ep_net_chem_vs_scratch", "ep_net_chem_vs_permft"}
    assert d["reported"]["shufft_reading"]["scope_note_required"] is False
    assert 0.4 < d["reported"]["l1ref"]["transfer_ratio"] < 0.6
    assert d["reported"]["auc_ptft_vs_scratch"]["delta"] > 0 and "survival" in d["reported"]
    assert d["reported"]["few_shot_steps_to_threshold"]["agent_steps"]["ptft"] == 2_621_440
    assert d["reported"]["negative_transfer"] is False
    sc, so = _scores(rng, 40.0, 5.0)                                            # PERM too close -> FAIL
    assert L.decide(sc, so, dec)["verdict"] == "FAIL"
    sc, so = _scores(rng, 40.0, 40.0, per_seed_shift=[-100, -100, 60, 60, 60])  # mean passes, 3 of 5 seeds -> FAIL
    d = L.decide(sc, so, dec)
    assert d["per_seed_rule"]["positive_seeds"] == 3 and d["verdict"] == "FAIL"
    sc, so = _scores(rng, 40.0, 40.0, shuf=40.0)                                # SHUF reading triggers the scope note
    d = L.decide(sc, so, dec)
    assert d["verdict"] == "PASS" and d["reported"]["shufft_reading"]["scope_note_required"] is True
    so["scratch"] = list(reversed(so["scratch"]))
    with pytest.raises(ValueError, match="same seed order"):
        L.decide(sc, so, dec)


# ------------------------------------------------------------------------------------------------ learner side
def test_learner_side_never_touches_the_sealed_set(tmp_path, monkeypatch):
    import l4_target as TG
    src = (ROOT / "scripts" / "l4_target.py").read_text()
    assert "l4_seal" not in src and "load_verified" not in src and "SALT_FILE" not in src
    refs = [ln.strip() for ln in src.splitlines() if "sealed_dir" in ln or "SEALED" in ln]
    assert len(refs) == 3 and refs[1] == 'if Path(spec["sealed_dir"]).exists():'   # only the existence check
    assert refs[0].startswith('"source_updates"') and refs[2].startswith("raise RefusedError")
    l1 = (ROOT / "scripts" / "l1_run.py").read_text()
    assert "l4_seal" not in l1 and "load_verified" not in l1
    spec = dict(TG.protocol_spec(), sealed_dir=str(tmp_path / "sealed" / "l4"))
    for k in S.salt_env_vars():
        monkeypatch.delenv(k)
    TG.guard_learner_side(spec)
    monkeypatch.setenv("CRUCIBLE6_TEST_SALT", "x")
    with pytest.raises(TG.RefusedError, match="salt-like"):
        TG.guard_learner_side(spec)
    monkeypatch.delenv("CRUCIBLE6_TEST_SALT")
    (tmp_path / "sealed" / "l4").mkdir(parents=True)
    with pytest.raises(TG.RefusedError, match="sealed directory"):
        TG.train_arm("ptft", [20], tmp_path / "nosrc", tmp_path / "out", spec)
    assert not (tmp_path / "out").exists()


def test_seal_refuses_while_training_or_with_salt(tmp_path, monkeypatch):
    import l4_seal as SEAL
    monkeypatch.setenv("CRUCIBLE6_L1_EVAL_SALT", "x")
    with pytest.raises(S.SealError, match="salt-like"):
        SEAL.mint(tmp_path / "l4", workers=1, n=2)
    monkeypatch.delenv("CRUCIBLE6_L1_EVAL_SALT")
    for k in S.salt_env_vars():
        monkeypatch.delenv(k)
    seen = {}

    def fake(patterns=("l1_run.py",)):
        seen["patterns"] = patterns
        return [4242]
    monkeypatch.setattr(S, "running_training_processes", fake)
    with pytest.raises(S.SealError, match="training processes"):
        SEAL.mint(tmp_path / "l4", workers=1, n=2)
    assert set(seen["patterns"]) == {"l1_run.py", "l4_target.py"} and not (tmp_path / "l4" / "salt").exists()


# ------------------------------------------------------------------------------------------------ toy end-to-end
def _env():
    env = {k: v for k, v in os.environ.items() if "SALT" not in k.upper() and k != "XLA_FLAGS"}
    env.update(PYTHONPATH=f"{ROOT / 'src'}:{ROOT / 'scripts'}", CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu")
    return env


def _source(out, cache, shuffle):
    cmd = [sys.executable, str(ROOT / "scripts" / "l1_run.py"), "--train-only", "--pilot", "--level", "0", "--mode",
           "intake", "--level-train-worlds", "2", "--n-worlds", "2", "--agent-steps", "1", "--chunk", "1",
           "--devices", "1", "--seeds", "20", "21", "--workers", "1", "--control-rollouts", "1", "--pool-cache",
           str(cache), "--out", str(out), "--hp"] + [f"{k}={v}" for k, v in TOY_HP.items()]
    return subprocess.Popen(cmd + (["--shuffle-feedback"] if shuffle else []), env=_env(), stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)


def _toy_spec(tmp_path, pool):
    import l4_target as TG
    ms = {"ptft": (1, 2), "scratch": (1, 2), "permft": (1, 2), "shufft": (1, 2), "l1ref": (2, 3)}
    return dict(TG.protocol_spec(), toy=True, ppo=dict(L.PPO, **TOY_HP), n_worlds=2, devices=1, chunk=1,
                milestones=ms, ckpt_every=1, pool=pool, pool_sha256=None, sealed_dir=str(tmp_path / "sealed" / "l4"))


def test_toy_end_to_end(tmp_path, monkeypatch):
    import l4_score as SC
    import l4_seal as SEAL
    import l4_target as TG
    from crucible6.env import ladder
    from crucible6.env.pool import WorldPool
    for k in S.salt_env_vars():
        monkeypatch.delenv(k)
    procs = [_source(tmp_path / "src", tmp_path / "pools", False), _source(tmp_path / "shuf", tmp_path / "pools2", True)]
    pool = WorldPool.build_selected(L.CFG, ladder.train_seeds(1, 40), 2, 1, 1, None, None)      # toy level-1 pool
    for p in procs:
        out, _ = p.communicate(timeout=900)
        assert p.returncode == 0, out[-3000:]
    src, shuf = tmp_path / "src", tmp_path / "shuf"
    ms, mh = json.loads((src / "manifest.json").read_text()), json.loads((shuf / "manifest.json").read_text())
    assert ms["shuffle_feedback"] is False and mh["shuffle_feedback"] is True
    assert ms["init_params_sha256"] == mh["init_params_sha256"] and set(ms["init_params_sha256"]) == {"20", "21"}
    assert len(ms["train_pool_content_sha256"]) == 64 and set(ms["checkpoint_sha256"]) == {"20", "21"}
    for s in (20, 21):
        assert hashlib.sha256((src / f"seed{s}" / "init_params.msgpack").read_bytes()).hexdigest() == \
            ms["init_params_sha256"][str(s)]
    spec = _toy_spec(tmp_path, pool)

    # tampered / mismatched sources are refused before anything is trained
    with pytest.raises(TG.RefusedError, match="shuffle_feedback"):
        TG.start_params("shufft", 20, src, spec)
    with pytest.raises(TG.RefusedError, match="shuffle_feedback"):
        TG.start_params("ptft", 20, shuf, spec)
    bad = tmp_path / "bad"
    subprocess.run(["cp", "-r", str(src), str(bad)], check=True)
    (bad / "seed20" / "init_params.msgpack").write_bytes(b"x" + (bad / "seed20" / "init_params.msgpack").read_bytes())
    TG.checksums(bad)                                         # consistent SHA256SUMS: only the recorded init differs
    with pytest.raises(TG.RefusedError, match="init hash recorded"):
        TG.start_params("scratch", 20, bad, spec)

    runs = {}
    for arm in L.ARMS:
        seeds = [20] if arm == "l1ref" else [20, 21]
        runs[arm] = tmp_path / f"t-{arm}"
        man = TG.train_arm(arm, seeds, shuf if arm == "shufft" else src, runs[arm], spec, workers=1, log=lambda m: None)
        assert man["finished"] and man["toy"] and set(man["seeds"]) == {str(s) for s in seeds}
        for s in seeds:
            snaps = man["seeds"][str(s)]["milestones"]
            assert sorted(int(m) for m in snaps) == list(spec["milestones"][arm])
        assert (runs[arm] / "SHA256SUMS").exists()
    st = json.loads((runs["scratch"] / "manifest.json").read_text())["seeds"]["20"]["start"]
    assert st["init_params_sha256"] == st["init_params_sha256_recorded"] == st["init_regenerated_sha256"]
    pt = json.loads((runs["ptft"] / "manifest.json").read_text())["seeds"]["20"]
    pm = json.loads((runs["permft"] / "manifest.json").read_text())["seeds"]["20"]
    assert pt["start"]["learner_sha256"] == pm["start"]["learner_sha256"]
    assert pt["start"]["start_params_sha256"] != pm["start"]["start_params_sha256"]
    # a complete run re-invoked trains nothing; an interrupted run resumes to the same parameters
    again = TG.train_arm("ptft", [20, 21], src, runs["ptft"], spec, workers=1, log=lambda m: None)
    assert again["seeds"]["20"]["milestones"] == pt["milestones"]

    class Kill(Exception):
        pass

    def killer(msg):
        if "milestone 1 saved" in msg:
            raise Kill()
    with pytest.raises(Kill):
        TG.train_arm("ptft", [20], src, tmp_path / "t-kill", spec, workers=1, log=killer)
    assert not (tmp_path / "t-kill" / "seed20" / "learner_u00002.msgpack").exists()
    k = TG.train_arm("ptft", [20], src, tmp_path / "t-kill", spec, workers=1, log=lambda m: None)
    assert k["seeds"]["20"]["milestones"]["2"]["params_sha256"] == pt["milestones"]["2"]["params_sha256"]
    assert k["seeds"]["20"]["milestones"]["2"]["sha256"] == pt["milestones"]["2"]["sha256"]

    # seal AFTER training; the learner side then refuses; 0700 / 0600
    sealed = Path(spec["sealed_dir"])
    rec = SEAL.mint(sealed, workers=1, allow_concurrent_training=True, n=2, log=lambda m: None)
    assert rec["test_config"] and all(v["overlap"] == 0 for v in rec["disjoint_from"].values())
    perms = S.permissions_report(sealed)
    assert perms["ok"] and perms["dir_mode"] == "0o700" and set(perms["files"].values()) == {"0o600"}
    with pytest.raises(TG.RefusedError, match="sealed directory"):
        TG.train_arm("scratch", [20], src, tmp_path / "t-late", spec, workers=1, log=lambda m: None)
    with pytest.raises(S.SealError, match="not a protocol sealed set"):
        SEAL.load_verified(sealed, spot_check=0, log=lambda m: None)

    out = tmp_path / "score"
    res = SC.score(None, [src], [shuf], list(runs.values()), out, sealed, seeds=(20, 21), l1ref_seeds=(20,),
                   dry_run=True, spot_check=2, spec=spec, log=lambda m: None)
    assert res["verdict"].startswith("DRY-RUN") and res["validity"]["valid"]
    d = res["decision"]
    assert set(d["tests"]) == {"ep_net_chem_vs_scratch", "ep_net_chem_vs_permft"}
    assert d["per_seed_rule"]["required"] == 4 and len(d["per_seed_rule"]["per_seed_delta_vs_scratch"]) == 2
    rep = d["reported"]
    assert {"shufft_vs_scratch", "shufft_reading", "ptft_vs_shufft", "zero_shot", "auc_mean_over_budgets",
            "auc_ptft_vs_scratch", "l1ref", "survival"} <= set(rep)
    assert rep["l1ref"]["seeds"] == [20] and set(rep["auc_mean_over_budgets"]) == {"ptft", "scratch", "permft", "shufft"}
    man = json.loads((out / "manifest.json").read_text())
    assert man["arm_seeds"]["l1ref_50m"] == [20] and man["arm_seeds"]["wait_only"] == [0]
    assert {r["arm"] for r in man["checkpoints"]} == set(L.ARMS)
    sums = (out / "SHA256SUMS").read_text()
    files = sorted(str(f.relative_to(out)) for f in out.rglob("*") if f.is_file() and f.name != "SHA256SUMS")
    assert all(f in sums for f in files) and len(files) == 2 + sum(len(v) for v in man["arm_seeds"].values())
    salt = (sealed / "salt").read_text()
    seeds = json.loads((sealed / "pool.json").read_text())["seeds_requested"]
    text = (out / "manifest.json").read_text() + (out / "decision.json").read_text()
    assert salt not in text and not any(str(s) in text for s in seeds)

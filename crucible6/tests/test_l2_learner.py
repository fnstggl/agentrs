"""L2 learner side (D6-72; EL_L2_design sections 5-7): the ACTION-BLIND prediction head (memory-only P baseline), the
learner-side TRANSITION STORE for the evaluator's episodic k-NN predictor, and the v4 training runner with R2 resume
(scripts/l2_train.py). No evaluator code: nothing here scores predictions.

* action_blind: the head is given WAIT for every planned action, in training and in predict (so predict cannot
  depend on the plan); it is declared in the header and the priors; non-blind learners are unchanged;
* store: training with the store on is bit-identical to training with it off; every stored window satisfies the
  window rule and its actions / targets are the agent's own (echo toy: the next grid encodes the action);
* runner: a toy run on admitted M4-thermal worlds, interrupted and re-invoked, reproduces the uninterrupted run's
  compared files and transition shards byte for byte.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import jax
import numpy as np
import pytest

from crucible6.learn import PPOHParams, PopLearner, PopulationSpec, TransitionStoreSpec, make_pop_train
from crucible6.learn.toy import echo_world

ROOT = Path(__file__).resolve().parents[1]
HP = PPOHParams(lr=3e-3, n_steps=8, n_minibatches=2, update_epochs=2, hidden=32, conv_channels=4, vec_hidden=16,
                ent_coef=0.01)


def _leaves(x):
    return [np.asarray(v) for v in jax.tree_util.tree_leaves(x)]


def test_action_blind_head_ignores_the_plan_and_is_declared():
    fe = echo_world()
    with pytest.raises(ValueError, match="predictive"):
        PopLearner(fe, PopulationSpec("independent"), 0, hp=HP, action_blind=True)
    PB = PopLearner(fe, PopulationSpec("independent"), 0, hp=HP, predictive=True, action_blind=True)
    PN = PopLearner(fe, PopulationSpec("independent"), 0, hp=HP, predictive=True)
    assert PB.header()["prediction_head"]["action_blind"] is True and "action_blind" not in PN.header()["prediction_head"]
    assert "action_blind" in PB.declared_priors()["architecture"]["prediction_head"]
    assert "action_blind" not in PN.declared_priors()["architecture"]["prediction_head"]
    init, train = make_pop_train(fe, PB, n_steps=8)
    carry, m = train(init(PB.init(n_worlds=4), jax.random.PRNGKey(0)), 60)
    assert np.isfinite(np.asarray(m["g0/pred_loss"])).all()
    ls = carry["ls"]
    hist = {"grid": np.zeros((3, 4, 2, 3, 3, 1), np.float32), "vec": np.ones((3, 4, 2, 2), np.float32)}
    p1 = PB.predict(ls, hist, None, np.ones((4, 2, 1), np.int32), 1)["probs"]
    p2 = PB.predict(ls, hist, None, np.full((4, 2, 1), 2, np.int32), 1)["probs"]
    p0 = PB.predict(ls, hist, None, np.zeros((4, 2, 1), np.int32), 1)["probs"]
    assert np.array_equal(np.asarray(p1), np.asarray(p2)) and np.array_equal(np.asarray(p1), np.asarray(p0))
    # echo toy: the next grid is a function of the action, so a blind head stays uncertain where a sighted one learns
    init_n, train_n = make_pop_train(fe, PN, n_steps=8)
    carry_n, _ = train_n(init_n(PN.init(n_worlds=4), jax.random.PRNGKey(0)), 60)
    q1 = PN.predict(carry_n["ls"], hist, None, np.ones((4, 2, 1), np.int32), 1)["probs"]
    assert float(np.asarray(q1)[:, :, 1, 1, 0, 3].mean()) > float(np.asarray(p1)[:, :, 1, 1, 0, 3].mean()) + 0.2
    with pytest.raises(ValueError):
        PN.load(PB.save(ls))                                       # a blind checkpoint never loads as a sighted one


def test_transition_store_does_not_change_training_and_records_own_windows():
    fe = echo_world(ep_len=6)
    PL = PopLearner(fe, PopulationSpec("independent"), 0, hp=HP, predictive=True, pred_horizons=(1, 2))
    spec = TransitionStoreSpec(k=12, horizons=(1, 2), n_bins=4)
    ls0 = PL.init(n_worlds=4)
    i0, t0 = make_pop_train(fe, PL, n_steps=8)
    i1, t1 = make_pop_train(fe, PL, n_steps=8, store=spec)
    c0, m0 = t0(i0(ls0, jax.random.PRNGKey(3)), 5)
    c1, m1 = t1(i1(ls0, jax.random.PRNGKey(3)), 5)
    assert all(np.array_equal(a, b) for a, b in zip(_leaves(c0), _leaves(c1)))          # training unchanged
    assert set(m1) - set(m0) == {f"_store/{k}" for k in ("bins", "vec", "actions", "t", "slot", "agent", "update",
                                                         "ok", "target_h1", "target_h2")}
    assert all(np.array_equal(np.asarray(m0[k]), np.asarray(m1[k])) for k in m0)
    st = {k[7:]: np.asarray(v) for k, v in m1.items() if k.startswith("_store/")}
    assert st["bins"].shape == (5, 12, 3, 3, 1) and st["bins"].dtype == np.uint8 and st["actions"].shape == (5, 12, 2)
    assert st["update"][:, 0].tolist() == [1, 2, 3, 4, 5] and st["ok"].all()
    # windows: t + 2 < 8 and no episode start inside (6-tick episodes: first = True at global steps 0, 6, 12, ...)
    assert (st["t"] <= 5).all()
    g = (st["update"] - 1) * 8 + st["t"]
    assert ((g + 1) % 6 != 0).all() and ((g + 2) % 6 != 0).all()
    # echo toy: the grid after action x shows cell (1, 1) = 1.0 iff x == 1 (bin 3) and (0, 0) = 0.5 iff x == 2 (bin 2)
    for h in (1, 2):
        a = st["actions"][..., h - 1]
        tg = st[f"target_h{h}"]
        assert np.array_equal(tg[..., 1, 1, 0], np.where(a == 1, 3, 0))
        assert np.array_equal(tg[..., 0, 0, 0], np.where(a == 2, 2, 0))
    # distinct windows within an update; different windows across updates
    keys = [set(zip(st["t"][u], st["slot"][u], st["agent"][u])) for u in range(5)]
    assert all(len(k) == 12 for k in keys) and len({frozenset(k) for k in keys}) > 1
    i2, t2 = make_pop_train(fe, PL, n_steps=2, store=spec)
    with pytest.raises(ValueError, match="longer"):
        t2(i2(ls0, jax.random.PRNGKey(0)), 1)


# ------------------------------------------------------------------------------------------------ the v4 runner
def _run(out, *extra, pool_cache, arm="predictive", devices=1, timeout=900):
    env = {k: v for k, v in os.environ.items() if k != "XLA_FLAGS"}
    env.update(PYTHONPATH=f"{ROOT / 'src'}:{ROOT / 'scripts'}", CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu")
    cmd = [sys.executable, str(ROOT / "scripts" / "l2_train.py"), "--arm", arm, "--updates", "4", "--chunk", "2",
           "--ckpt-every", "2", "--n-worlds", "2", "--n-train-worlds", "2", "--pool-cache", str(pool_cache),
           "--workers", "2", "--devices", str(devices), "--transition-store", "3", "--out", str(out), *extra,
           "--hp", "n_steps=8", "hidden=16", "conv_channels=4", "vec_hidden=8"]
    return subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)


def _files(d: Path) -> dict:
    import m3_resume as R
    out = {n: (d / n).read_bytes() for n in R.compared_files(d)}
    out.update({f"transitions/{p.name}": p.read_bytes() for p in sorted((d / "transitions").iterdir())})
    return out


def test_runner_resumes_byte_identically_with_the_store(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    pools = tmp_path / "pools"
    ref = _run(tmp_path / "ref", pool_cache=pools)
    assert ref.returncode == 0, ref.stderr[-3000:]
    cut = _run(tmp_path / "cut", "--deadline", "1", pool_cache=pools)                 # stops after the first chunk
    assert cut.returncode == 0 and '"status": "deadline"' in cut.stdout, cut.stderr[-3000:]
    assert not (tmp_path / "cut" / "complete.json").exists()
    (tmp_path / "cut" / "transitions" / "tr_00004.msgpack.tmp").write_bytes(b"torn")  # a torn store write
    bad = _run(tmp_path / "cut", pool_cache=pools, arm="action_blind")
    assert bad.returncode == 3 and "identity differs" in bad.stderr
    res = _run(tmp_path / "cut", pool_cache=pools)
    assert res.returncode == 0 and "RESUME from the committed checkpoint u=2" in (tmp_path / "cut" / "train.log").read_text()
    a, b = _files(tmp_path / "ref"), _files(tmp_path / "cut")
    assert sorted(a) == sorted(b) and all(a[k] == b[k] for k in a), [k for k in a if a.get(k) != b.get(k)]
    assert any("tr_00004.msgpack.tmp" in p.name for p in (tmp_path / "cut" / "aside").iterdir())
    ident = json.loads((tmp_path / "ref" / "identity.json").read_text())
    assert ident["prediction"]["action_blind"] is False and ident["transition_store"]["k_per_update_per_device"] == 3
    assert ident["config"]["family"] == "M4-thermal" and ident["population"] == "shared"
    from flax import serialization
    sh = serialization.msgpack_restore((tmp_path / "ref" / "transitions" / "tr_00004.msgpack").read_bytes())
    assert sorted(set(sh["fields"]["update"].tolist())) == [3, 4] and sh["fields"]["bins"].shape[1:] == (7, 7, 36)
    assert json.loads((tmp_path / "ref" / "transitions" / "STORE.json").read_text())["spec"]["horizons"] == [1, 2, 4]
    # data parallel: each device samples its own windows
    dp = _run(tmp_path / "dp", pool_cache=pools, devices=2)
    assert dp.returncode == 0, dp.stderr[-3000:]
    sh = serialization.msgpack_restore((tmp_path / "dp" / "transitions" / "tr_00002.msgpack").read_bytes())
    assert sorted(set(sh["fields"]["device"].tolist())) == [0, 1]


def test_prediction_window_stride_option():
    fe = echo_world()
    with pytest.raises(ValueError, match="pred_stride"):
        PopLearner(fe, PopulationSpec("independent"), 0, hp=HP, pred_stride=2)
    with pytest.raises(ValueError, match="pred_stride"):
        PopLearner(fe, PopulationSpec("independent"), 0, hp=HP, predictive=True, pred_stride=0)
    P4 = PopLearner(fe, PopulationSpec("independent"), 0, hp=HP, predictive=True, pred_stride=4)
    P1 = PopLearner(fe, PopulationSpec("independent"), 0, hp=HP, predictive=True)
    assert P4.header()["prediction_head"]["window_stride"] == 4 and "window_stride" not in P1.header()["prediction_head"]
    init, train = make_pop_train(fe, P4, n_steps=8)
    carry, m = train(init(P4.init(n_worlds=4), jax.random.PRNGKey(0)), 120)
    pl = np.asarray(m["g0/pred_loss"])
    assert np.isfinite(pl).all() and float(pl[-10:].mean()) < 0.5 * float(pl[0])          # still learns the echo
    i1, t1 = make_pop_train(fe, P1, n_steps=8)
    c1, m1 = t1(i1(P1.init(n_worlds=4), jax.random.PRNGKey(0)), 3)
    assert not np.array_equal(np.asarray(m1["g0/pred_loss"]), pl[:3])                    # a different loss


# ------------------------------------------------------------------------------------------------ M4-thermal-L2 arms
L2_SEED = 1501527759                                # admitted at the first try (tests/test_gen_l2.py ADMITTED)


def _l2_world():
    from crucible6.env.pool import WorldPool
    from crucible6.gen import l2
    cfg = l2.family_config_l2("M4-thermal-L2")
    p, s0, rep, used = l2.generate_admitted_l2(cfg, L2_SEED, max_tries=1)
    base = WorldPool(cfg, [L2_SEED], [p], [s0], [{"seed_requested": L2_SEED, "seed_used": int(used)}])
    return cfg, base, int(rep["l2"]["target"]), rep["shuffle_programs"]


def test_shuffled_arm_resets_recurrent_state_and_sees_no_world_identity():
    """D6-76: in the shuffled-mechanism pool each world's 5 programs recur in a fixed order; the learner must reset
    its recurrent state at every episode start and receive no world identity."""
    import jax.numpy as jnp
    from crucible6.env import VecEnv
    from crucible6.gen import l2
    cfg, base, r, progs = _l2_world()
    shuf = l2.shuffled_pool(base, [r], [progs])
    M = len(shuf)
    assert M == 1 + l2.SHUFFLE_K
    # (1) what the learner receives: observations only, identical for every program variant of the world
    fe = VecEnv(cfg, "jax", n_worlds=M, mode="intake", pool=shuf, order="sequential", horizon=4).functional()
    es, obs = fe.reset(jax.random.PRNGKey(0))
    assert set(obs) == {"grid", "vec"}
    g, v = np.asarray(obs["grid"]), np.asarray(obs["vec"])
    assert all(np.array_equal(g[i], g[0]) and np.array_equal(v[i], v[0]) for i in range(M))
    assert len({np.asarray(es["params"]["rx_cond"])[i, r].tobytes() for i in range(M)}) == M   # programs differ
    # (2) the training path: episode-start flags exactly at every world reset (4-tick episodes)
    PL = PopLearner(cfg, PopulationSpec("shared"), 0, hp=PPOHParams(**dict(dataclasses_hp(), n_steps=12)),
                    predictive=True, pred_horizons=(1, 2, 4), pred_stride=4)
    fe2 = VecEnv(cfg, "jax", n_worlds=2, mode="intake", pool=shuf, order="shuffle", horizon=4).functional()
    init, train = make_pop_train(fe2, PL, n_steps=12, debug=True)
    carry, m = train(init(PL.init(), jax.random.PRNGKey(1)), 3)
    first = np.asarray(m["_dbg/first"])                                     # [U, T, B, A]
    want = (np.arange(12) % 4 == 0)[None, :, None, None]
    assert np.array_equal(first, np.broadcast_to(want, first.shape))
    # (3) at an episode start the policy ignores whatever recurrent state it carried
    ls = carry["ls"]
    o1 = {"grid": g[:2], "vec": v[:2]}
    H = [np.asarray(h) for h in ls["hidden"]]
    rnd = [np.random.default_rng(5).normal(size=h.shape).astype(np.float32) for h in H]
    zero = [np.zeros_like(h) for h in H]
    a = PL.policy_dist(ls, o1, rnd, first=np.ones((2, cfg.n_agents), bool))
    b = PL.policy_dist(ls, o1, zero, first=np.ones((2, cfg.n_agents), bool))
    c = PL.policy_dist(ls, o1, rnd, first=np.zeros((2, cfg.n_agents), bool))
    assert np.array_equal(np.asarray(a["action_probs"]), np.asarray(b["action_probs"]))
    assert not np.allclose(np.asarray(a["action_probs"]), np.asarray(c["action_probs"]))
    assert jnp is not None


def dataclasses_hp():
    import dataclasses
    return {k: v for k, v in dataclasses.asdict(HP).items() if k != "anneal_updates"}


def _run_l2(out, pool_dir, *extra, timeout=900):
    env = {k: v for k, v in os.environ.items() if k != "XLA_FLAGS"}
    env.update(PYTHONPATH=f"{ROOT / 'src'}:{ROOT / 'scripts'}", CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu")
    cmd = [sys.executable, str(ROOT / "scripts" / "l2_train.py"), "--family", "M4-thermal-L2", "--pool-dir",
           str(pool_dir), "--updates", "2", "--chunk", "1", "--ckpt-every", "2", "--n-worlds", "1", "--out", str(out),
           *extra, "--hp", "n_steps=12", "hidden=16", "conv_channels=4", "vec_hidden=8"]
    return subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)


def test_l2_runner_shuffled_curriculum_start_and_store_export(tmp_path):
    from flax import serialization
    from crucible6.evalx.l2.store import TransitionStore
    from crucible6.gen.l2 import pools as LP
    sys.path.insert(0, str(ROOT / "scripts"))
    cfg, base, r, progs = _l2_world()
    pd = tmp_path / "l2pool"
    LP.save(pd, "M4-thermal-L2-train", base, {"targets": [r], "programs": [progs], "summaries": base.summaries})
    sh = _run_l2(tmp_path / "shuf", pd, "--arm", "predictive", "--pred-stride", "4", "--shuffled")
    assert sh.returncode == 0, sh.stderr[-3000:]
    ident = json.loads((tmp_path / "shuf" / "identity.json").read_text())
    assert ident["shuffled_mechanism"] is True and ident["train_pool"]["n"] == 5 and ident["train_pool"]["shuffled"]
    assert ident["prediction"]["horizons"] == [1, 2, 4] and ident["prediction"]["window_stride"] == 4
    st = _run_l2(tmp_path / "src", pd, "--arm", "predictive", "--pred-stride", "4", "--transition-store", "4")
    assert st.returncode == 0, st.stderr[-3000:]
    shard = serialization.msgpack_restore((tmp_path / "src" / "transitions" / "tr_00002.msgpack").read_bytes())
    assert {"world", "tick"} <= set(shard["fields"]) and set(shard["fields"]["world"].tolist()) == {0}
    import l2_store_export as X
    rep = X.export(tmp_path / "src", tmp_path / "store.npz")
    store = TransitionStore.load(tmp_path / "store.npz")
    assert len(store) == rep["n"] > 0 and store.header["pool"]["world_seeds"] == [L2_SEED]
    assert store.key_bins.shape[1:] == (3, 36) and store.future_bins.shape[1:] == (3, 3, 36)
    assert (store.future_bins != 255).all() and (store.actions >= 0).all()
    with pytest.raises(SystemExit, match="shuffled"):
        X.export(tmp_path / "shuf", tmp_path / "bad.npz")
    # curriculum start: the source's final parameters, a fresh optimiser
    cu = _run_l2(tmp_path / "cur", pd, "--arm", "predictive", "--pred-stride", "4", "--init-from",
                 str(tmp_path / "src"))
    assert cu.returncode == 0, cu.stderr[-3000:]
    ic = json.loads((tmp_path / "cur" / "identity.json").read_text())
    import hashlib
    assert ic["init_from"]["final_sha256"] == hashlib.sha256((tmp_path / "src" / "final.msgpack").read_bytes()).hexdigest()
    import l2_train as T
    PL = T.make_learner(cfg, "predictive", 0, 2, "shared", T.parse_hp(["n_steps=12", "hidden=16", "conv_channels=4",
                                                                        "vec_hidden=8"]), 4)
    src, ini = PL.load((tmp_path / "src" / "final.msgpack").read_bytes()), PL.load(
        (tmp_path / "cur" / "init.msgpack").read_bytes())
    assert all(np.array_equal(a, b) for a, b in zip(_leaves(src["groups"][0]["params"]),
                                                     _leaves(ini["groups"][0]["params"])))
    assert all(float(np.abs(x).sum()) == 0.0 for x in _leaves(ini["groups"][0]["opt_state"]))   # fresh Adam
    assert any(float(np.abs(x).sum()) > 0.0 for x in _leaves(src["groups"][0]["opt_state"]))

"""WS-DIAG development diagnostics (experiments/diagnosis/phase2): software checks only, never evidence.

* the evaluator-side training observer does not change training (bit-identical parameters with and without it), so
  nothing it computes reaches the learner;
* the instrumented evaluator acts exactly like discovery.rollout.run_episode for the same checkpoint and key;
* the analysis metrics agree with the rollout engine's own totals.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

C6 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(C6 / "experiments" / "diagnosis" / "phase2"))

jax = pytest.importorskip("jax")


@pytest.fixture(scope="module")
def tiny():
    from crucible6.gen import disc
    pool, recs = disc.build_pool("A-mixed", 5, "train", start=7000)
    return pool, recs


def _trainer(pool, recs, observer, seed=3):
    import diag as D
    from crucible6.env.vecenv import VecEnv
    from crucible6.learn.train import FusedTrainer
    cfg = pool.cfg
    hp = D.hp_with(n_steps=8)
    L = D.make_learner("ppo", cfg, seed, hp=hp)
    obs = D.TrainObserver(cfg, recs) if observer else None
    fe = VecEnv(cfg, "jax", n_worlds=4, mode="intake", pool=pool, horizon=cfg.horizon, order="shuffle",
                step_observer=obs).functional()
    tr = FusedTrainer(fe, L.fused_core(), chunk=2, info_sink_keys=("ev",) if observer else None)
    ls, _, rows = tr.run(L.state, 2, jax.random.PRNGKey(5), jax.random.PRNGKey(6))
    return ls, rows, tr


def test_observer_does_not_change_training(tiny):
    pool, recs = tiny
    a, rows_a, _ = _trainer(pool, recs, observer=False)
    b, rows_b, tr = _trainer(pool, recs, observer=True)
    la, lb = jax.tree_util.tree_leaves(a["params"]), jax.tree_util.tree_leaves(b["params"])
    assert all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(la, lb))
    assert [r["loss"] for r in rows_a] == [r["loss"] for r in rows_b]
    side = tr.last_side["ev"]
    assert set(side) == {"w", "cred", "caused", "trig", "act", "valid", "ok"}
    assert np.asarray(side["valid"]).shape[:2] == (2, 8)


def test_instrumented_evaluator_matches_rollout_engine(tiny):
    import diag as D
    import jax.numpy as jnp
    from crucible6.discovery import disc_metric as DM
    from crucible6.discovery import rollout as RO
    from crucible6.learners.interface import FrozenView
    pool, recs = tiny
    cfg = pool.cfg
    ws = D.ws_of(pool, "tiny")
    L = D.make_learner("ppo", cfg, 1)
    blob = L.save_checkpoint()
    res, rec, world = D.evaluate("ppo", cfg, 1, blob, blob, ws, recs, 1, "test/diag/eq", T=40)
    fv = FrozenView(L)
    core = fv.fused_core()
    ep = RO.run_episode(cfg, core, core.policy_params(fv.state), ws, RO.policy_key("test/diag/eq"), T=40,
                        detector=DM.attributed_detector(cfg),
                        aux={k: jnp.asarray(v) for k, v in DM.record_aux(recs).items()})
    assert np.array_equal(ep.rec["actions"], rec["actions"])
    assert np.array_equal(ep.rec["credited"], rec["credited"])
    tot = ep.totals()
    pw = res["per_world"]
    alive0 = ep.rec["valid"][0].astype(bool)
    ref_len = (tot["ep_len"] * alive0).sum(1) / np.maximum(alive0.sum(1), 1)
    assert np.allclose(pw["ep_len"], ref_len)
    ref_caused = (tot["caused"] * alive0).sum(1) / np.maximum(alive0.sum(1), 1)
    assert np.allclose(pw["caused"], ref_caused)
    assert np.allclose(pw["kl_ref"], 0.0, atol=1e-6)            # reference = the same weights
    assert all(abs(h - np.log(22)) < 0.05 for h in pw["entropy"])  # head gain 0.01: near-uniform at init

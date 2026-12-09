"""Evaluator-side event stream (lead request for WS-DX / WS-FAM, 2026-12-08; contract v5 4.3.1):

* names and shapes are those of the WS-DX rollout engine (discovery.rollout REC_KEYS / WORLD_KEYS), plus deaths,
  per-agent carried-matter changes and the world's external energy / matter flows;
* values agree with the world, the environment info and the learner's own observation of the same tick;
* learner inputs (observations, batch, parameters, recurrent state) are bit-identical with the stream on and off,
  on the fused training path, the fused rollout-only path and the object path; no stream key enters a learner batch;
  no module of crucible6.learners imports the stream code;
* the stream files carry exact lifetime transition indices, the run identity and checkpoint markers (supported
  intervals), are append-only with sha256 per chunk, directory 0700 and files 0600;
* every world episode of a stream replays EXACTLY from the pool's initial state and the recorded actions, and
  gen.disc.detect run on the replayed transitions equals the stream's attributed-detector output (WS-DX's
  disc_metric.attributed_detector on Family A worlds);
* the optional detector hooks (memory form with 4 or 5 outputs; WS-DX attributed form with per-pool-world aux);
* off by default (nothing computed); v2 / v3 worlds refuse it; evaluation streams name the evaluated checkpoint;
  knowledge_state_sha256 for verifiers.
"""
import hashlib
import os
import stat

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from crucible6 import schema
from crucible6.benchmarks.runner import FusedRunner, ObjectRunner, RunConfig
from crucible6.config import M2Config, WorldConfig
from crucible6.env import VecEnv
from crucible6.benchmarks.evaluator_stream import (EV_KEYS, EV_REC_EXTRA_KEYS, EV_REC_KEYS, EV_SLOT_KEYS,
                                                   EV_WORLD_EXTRA_KEYS, EV_WORLD_KEYS, EvaluatorStream,
                                                   EvaluatorStreamError, evaluation_stream_factory, provenance_observer,
                                                   read_stream, replay_episode, trajectory_record, world_episodes)
from crucible6.env.experience import LEARNER_BATCH_KEYS, check_learner_batch
from crucible6.env.pool import WorldPool
from crucible6.learn import PPOHParams
from crucible6.learners.baselines import RandomLearner
from crucible6.learners.interface import FrozenView
from crucible6.learners.ppo_adapter import RecurrentPPO

CFG = WorldConfig(height=12, width=12, n_agents=3, n_sources=3, horizon=10)
OBS = provenance_observer(CFG)                         # injected by the harness side (benchmarks.evaluator_stream)
SMALL = PPOHParams(n_steps=8, n_minibatches=2, update_epochs=2, hidden=16, conv_channels=4, vec_hidden=8, lr=3e-3)


@pytest.fixture(scope="module")
def pool():
    return WorldPool.build(CFG, [11, 12, 13], workers=1)


def _leaves_equal(a, b):
    la, lb = jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)
    return len(la) == len(lb) and all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(la, lb))


def test_names_and_shapes_follow_ws_dx(pool):
    from crucible6.discovery.rollout import REC_KEYS, WORLD_KEYS
    assert EV_REC_KEYS == tuple(k for k in REC_KEYS if k != "obs_proj")   # obs_proj: WS-DX's own leak test
    assert EV_WORLD_KEYS == WORLD_KEYS
    E = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=pool, horizon=10, step_observer=OBS)
    assert E.evaluator_events and E.functional().evaluator_events and "ev" in E.functional().info_keys
    E.reset(jax.random.PRNGKey(0))
    _, _, _, info = E.step(np.zeros((2, 3), np.int32))
    ev = info["ev"]
    assert set(ev) == set(EV_REC_KEYS + EV_REC_EXTRA_KEYS + EV_WORLD_KEYS + EV_WORLD_EXTRA_KEYS + EV_SLOT_KEYS)
    R = pool.padded_params()["rx_reactants"].shape[1]
    K = CFG.chemistry.n_species
    for k in EV_REC_KEYS + ("died",):
        assert ev[k].shape == ((2, 3, 2) if k == "pos" else (2, 3)), k
    assert ev["dcarry"].shape == (2, 3, K) and ev["energy_in"].shape == ev["energy_out"].shape == (2,)
    assert ev["atoms_in"].ndim == 2 and ev["atoms_in"].shape[0] == 2
    assert ev["rx_cell"].shape == ev["rx_agent"].shape == (2, R) and ev["slot_world"].shape == ev["tick"].shape == (2,)
    assert "ev" not in LEARNER_BATCH_KEYS and not (set(EV_KEYS) - {"valid"}) & LEARNER_BATCH_KEYS  # valid = active


def test_off_by_default_and_v1_only(pool):
    E = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=pool, horizon=10)
    assert not E.evaluator_events and "ev" not in E.functional().info_keys
    E.reset(jax.random.PRNGKey(0))
    assert "ev" not in E.step(np.zeros((2, 3), np.int32))[3]
    cfg2 = WorldConfig(height=12, width=12, n_agents=3, n_sources=3, m2=M2Config())
    with pytest.raises(NotImplementedError):
        provenance_observer(cfg2)
    with pytest.raises(NotImplementedError):
        VecEnv(CFG, "ref", n_worlds=2, mode="viability", pool=pool, horizon=10, step_observer=OBS)
    with pytest.raises(TypeError):                                     # the hook takes an observer object only
        VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=pool, horizon=10, step_observer=lambda st, ctx: 0)


def test_values_agree_with_world_info_and_observation(pool):
    E = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=pool, horizon=10, step_observer=OBS)
    obs = E.reset(jax.random.PRNGKey(0))
    vec = schema.obs_vec_fields(CFG)
    key = jax.random.PRNGKey(3)
    react = schema.a_react(CFG)
    t_world = np.zeros(2, np.int64)
    seen_world = set()
    prev = prev_wd = None
    for _ in range(40):
        key, k = jax.random.split(key)
        a = np.asarray(jax.random.randint(k, (2, 3), 0, schema.n_actions(CFG)), np.int32)
        obs2, r, done, info = E.step(a)
        ev = info["ev"]
        np.testing.assert_array_equal(ev["actions"], a)
        np.testing.assert_array_equal(ev["valid"], info["valid"])
        np.testing.assert_array_equal(ev["credited"], np.rint(info["chem_step"]).astype(np.int32))
        v = ev["valid"]
        # pre-tick body state as the learner observed it at this tick (internal vector of its observation)
        np.testing.assert_allclose((ev["energy"] / 1000.0)[v], obs["vec"][..., vec.index("energy")][v], atol=1e-6)
        np.testing.assert_allclose((ev["carry_units"] / CFG.carry_cap)[v],
                                   obs["vec"][..., vec.index("carry_total")][v], atol=1e-6)
        np.testing.assert_array_equal(ev["react_tried"], v & (a == react))
        assert np.all((ev["r_star"] < 0) | (ev["react_tried"] & (ev["ok"] == 1)))
        np.testing.assert_array_equal(ev["rx_agent"].sum(-1), (ev["r_star"] >= 0).sum(-1))
        np.testing.assert_array_equal(ev["tick"], t_world)
        assert (ev["rx_cell"] >= 0).all() and ((ev["pos"] >= 0) & (ev["pos"] < 12)).all()
        assert not (ev["died"] & ~v).any() and (ev["energy_in"] >= 0).all() and (ev["energy_out"] >= 0).all()
        if prev is not None:                       # carried matter: the change recorded at t-1 = carry(t) - carry(t-1)
            same = ~prev_wd[:, None] & prev["valid"] & v
            np.testing.assert_array_equal((prev["carry_units"] + prev["dcarry"].sum(-1))[same], ev["carry_units"][same])
        seen_world |= set(ev["slot_world"].tolist())
        t_world = np.where(info["world_done"], 0, t_world + 1)
        prev, prev_wd = ev, np.asarray(info["world_done"], bool)
        obs = obs2
    assert len(seen_world) == 3                                       # resets moved slots to other pool worlds


def _ppo_run(fe, tmp_path, name, stream=None):
    L = RecurrentPPO(CFG, 7, hp=SMALL)
    r = FusedRunner(L, fe, RunConfig(experiment_id="test/v5", world_id="test/pool", run_id=name,
                                     out_dir=tmp_path / name, max_transitions=150, chunk=2, budgets=(),
                                     keep_checkpoints=False), evaluator_stream=stream)
    return L, r, r.run()


def test_learner_inputs_are_identical_with_the_stream_on_and_off(pool, tmp_path):
    off = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=pool, horizon=10).functional()
    on = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=pool, horizon=10, step_observer=OBS).functional()
    # fused training path (FusedTrainer with / without the event side output)
    La, ra, resa = _ppo_run(off, tmp_path, "off")
    st = EvaluatorStream(tmp_path / "ev-ppo", "on", CFG, pool)
    Lb, rb, resb = _ppo_run(on, tmp_path, "on", st)
    assert _leaves_equal(La.state, Lb.state)                          # params, optimiser, rng, recurrent state
    assert _leaves_equal(ra.carry[5], rb.carry[5]) and _leaves_equal(ra.carry[4]["state"], rb.carry[4]["state"])
    assert resa["experience"]["run"] == resb["experience"]["run"]
    assert st.n == resb["experience"]["run"]["learner_updates"]
    # fused rollout-only path
    out = []
    for fe, stream in ((off, None), (on, EvaluatorStream(tmp_path / "ev-rnd", "rnd", CFG))):
        L = RandomLearner(CFG, 0)
        r = FusedRunner(L, fe, RunConfig(experiment_id="test/v5", world_id="test/pool", run_id="rnd",
                                         out_dir=tmp_path / f"r{stream is None}", max_transitions=200,
                                         rollout_steps=10, budgets=(), keep_checkpoints=False),
                        evaluator_stream=stream)
        r.run()
        out.append(r.carry)
    assert _leaves_equal(out[0], out[1])
    # object path
    acts = []
    for ev_on in (False, True):
        env = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=pool, horizon=10,
                     step_observer=OBS if ev_on else None)
        L = RandomLearner(CFG, 0)
        seen = []
        orig_act, orig_obs = L.act, L.observe

        def spy(o, orig=orig_act, seen=seen):
            a = orig(o)
            seen.append((L.layout.merge(o), np.asarray(a.physical_action_id)))
            return a

        def spy_obs(tr, orig=orig_obs, seen=seen):
            assert type(tr).__name__ == "Transition" and len(tr) == 7     # never the evaluator record
            seen.append(tuple(np.asarray(x) for x in (tr.declared_reward, tr.terminated, tr.truncated, tr.active)))
            return orig(tr)
        L.act, L.observe = spy, spy_obs
        ObjectRunner(L, env, RunConfig(experiment_id="test/v5", world_id="test/pool", run_id="o",
                                       out_dir=tmp_path / f"o{ev_on}", max_transitions=100, rollout_steps=10,
                                       budgets=(), keep_checkpoints=False),
                     evaluator_stream=EvaluatorStream(tmp_path / "ev-obj", "o", CFG) if ev_on else None).run()
        acts.append(seen)
    assert len(acts[0]) == len(acts[1])
    for x0, x1 in zip(*acts):
        assert _leaves_equal(x0, x1)


def test_no_stream_key_reaches_a_learner_batch_and_learners_never_import_the_stream(pool):
    import re
    from pathlib import Path
    from crucible6.learn import PPORNN
    from crucible6.learn.train import FusedTrainer
    fe = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=pool, horizon=10, step_observer=OBS).functional()
    seen = []

    class Spy(PPORNN):
        def policy_step(self, params, hidden, obs, first, key):
            seen.append(("step", sorted(obs)))
            return super().policy_step(params, hidden, obs, first, key)

        def update_ex(self, params, opt_state, extra, batch, rng, axis_name=None):
            seen.append(("batch", sorted(batch)))
            return super().update_ex(params, opt_state, extra, batch, rng, axis_name=axis_name)

    L = Spy(CFG, 0, hp=SMALL)
    tr = FusedTrainer(fe, L, chunk=1, info_sink_keys=("ev",))
    tr.run(L.init(), 1, jax.random.PRNGKey(0), jax.random.PRNGKey(1))
    assert tr.last_side["ev"]["valid"].shape == (1, SMALL.n_steps, 2, 3)
    assert {k for kind, keys in seen if kind == "step" for k in keys} == {"grid", "vec"}
    batches = [keys for kind, keys in seen if kind == "batch"]
    assert batches
    for keys in batches:
        check_learner_batch(dict.fromkeys(keys))
        assert "ev" not in keys and not set(keys) & (set(EV_KEYS) - {"valid"})
    src = Path(__file__).resolve().parents[1] / "src" / "crucible6"
    evaluator = re.compile(r"evaluator_stream|EvaluatorStream|provenance_observer|provenance_fields|react_attribution"
                           r"|disc_metric|jax_detector")
    for pkg in ("learners", "learn", "env"):                          # learner side: no route to the evaluator code
        for f in sorted((src / pkg).rglob("*.py")):
            txt = "\n".join(line for line in f.read_text().splitlines() if not line.lstrip().startswith("#"))
            hits = [m for m in evaluator.findall(txt) if not (pkg == "env" and f.name == "signals.py"
                                                              and m == "react_attribution")]
            assert not hits, f"{f} references evaluator code {hits}"
    for f in sorted((src / "learners").rglob("*.py")):                # and learners never touch the hook or its info
        assert not re.search(r"step_observer|info\[\"ev\"\]", f.read_text()), f


def test_stream_files_identity_checkpoints_and_integrity(pool, tmp_path):
    fe = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=pool, horizon=10, step_observer=OBS).functional()
    d = tmp_path / "stream"
    st = EvaluatorStream(d, "run-s", CFG, pool, experiment_id="test/v5")
    L = RandomLearner(CFG, 0)
    with pytest.raises(ValueError):                                    # a stream belongs to one run
        FusedRunner(L, fe, RunConfig(experiment_id="test/v5", world_id="test/pool", run_id="other",
                                     out_dir=tmp_path / "x", max_transitions=10), evaluator_stream=st)
    res = FusedRunner(L, fe, RunConfig(experiment_id="test/v5", world_id="test/pool", run_id="run-s",
                                       out_dir=tmp_path / "s", max_transitions=300, rollout_steps=10, chunk=2,
                                       budgets=(100, 200), keep_checkpoints=False), evaluator_stream=st).run()
    assert stat.S_IMODE(os.stat(d).st_mode) == 0o700
    assert all(stat.S_IMODE(os.stat(f).st_mode) == 0o600 for f in d.iterdir())
    s = read_stream(d)
    assert s.header["run_id"] == "run-s" and s.header["pool"]["n_worlds"] == 3 and s.header["exact_transitions"]
    assert s.run["learner_name"] == "random" and s.run["world_distribution_id"] == "test/pool"
    assert s.run["experiment_id"] == "test/v5" and len(s.run["source_commit"]) == 40
    assert len(s) == 2 * res["chunks"]                                 # one file per rollout of 10 steps
    total = 0
    for i in range(len(s)):
        c = s.chunk(i)
        ti = c["transition_index"]
        assert ti.shape == (10, 2) and (ti[:, 0] == ti[:, 1]).all() and ti[0, 0] == total
        per = c["rec/valid"].reshape(10, -1).sum(1)
        np.testing.assert_array_equal(ti[1:, 0] - ti[:-1, 0], per[:-1])
        total += int(per.sum())
    assert total == res["experience"]["run"]["agent_environment_transitions"]
    # checkpoint markers = the run record's checkpoints; every chunk lies in a supported interval
    ck = [c["checkpoint_sha256"] for c in res["checkpoints"]]
    assert [r["checkpoint_sha256"] for r in s.checkpoints] == ck and len(ck) == 4       # 0, 100, 200, final
    for r in s.checkpoints:
        assert r["agent_environment_transitions"] in [c["agent_environment_transitions"] for c in res["checkpoints"]]
    for i, (before, after) in s.interval.items():
        lo = next(r for r in s.checkpoints if r["checkpoint_sha256"] == before)
        hi = next(r for r in s.checkpoints if r["checkpoint_sha256"] == after)
        row = s.chunk_rows[i]
        assert lo["lifetime_transitions"] <= row["transition_start"]
        assert row["transition_start"] + row["transitions"] <= hi["lifetime_transitions"]
    z = s.pool()
    assert np.array_equal(z["params/1/rx_reactants"], pool.params[1]["rx_reactants"])
    assert np.array_equal(z["states/agent_energy"], pool.stacked_states()["agent_energy"])
    with pytest.raises(EvaluatorStreamError):
        EvaluatorStream(d, "again", CFG)                               # append-only: never reopened
    f = d / "chunk-000000.npz"
    raw = bytearray(f.read_bytes())
    raw[len(raw) // 2] ^= 0xFF                                        # (a zip's last bytes are already zero)
    os.chmod(f, 0o600)
    f.write_bytes(bytes(raw))
    with pytest.raises(EvaluatorStreamError):
        read_stream(d)


def test_lifetime_transition_index_continues_from_the_checkpoint(pool, tmp_path):
    fe = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=pool, horizon=10, step_observer=OBS).functional()
    L = RandomLearner(CFG, 0)
    r1 = FusedRunner(L, fe, RunConfig(experiment_id="test/v5", world_id="test/pool", run_id="a", out_dir=tmp_path / "a",
                                      max_transitions=60, rollout_steps=10, budgets=(), keep_checkpoints=False)).run()
    n1 = r1["experience"]["run"]["agent_environment_transitions"]
    L2 = RandomLearner(CFG, 1)
    L2.load_checkpoint(L.save_checkpoint())                            # carries lifetime experience (meta)
    st = EvaluatorStream(tmp_path / "s2", "b", CFG, pool)
    FusedRunner(L2, fe, RunConfig(experiment_id="test/v5", world_id="test/pool", run_id="b", out_dir=tmp_path / "b",
                                  max_transitions=60, rollout_steps=10, budgets=(), keep_checkpoints=False),
                evaluator_stream=st).run()
    s = read_stream(tmp_path / "s2")
    assert s.chunk(0)["transition_index"][0, 0] == n1 == s.chunk_rows[0]["transition_start"]
    assert s.checkpoints[0]["lifetime_transitions"] == n1 and s.checkpoints[0]["agent_environment_transitions"] == 0


def test_every_world_episode_replays_exactly(pool, tmp_path):
    fe = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=pool, horizon=10, step_observer=OBS,
                trial_episodes=2).functional()
    st = EvaluatorStream(tmp_path / "s", "rp", CFG, pool)
    FusedRunner(RecurrentPPO(CFG, 3, hp=SMALL), fe, RunConfig(experiment_id="test/v5", world_id="test/pool",
                                                             run_id="rp", out_dir=tmp_path / "rp",
                                                             max_transitions=200, chunk=1, budgets=(),
                                                             keep_checkpoints=False), evaluator_stream=st).run()
    s = read_stream(tmp_path / "s")
    a = s.concat()
    eps = world_episodes(s, a)
    assert len({e["pool_world"] for e in eps}) == 3 and all(e["complete_start"] for e in eps)
    assert sum(e["active_transitions"] for e in eps) == int(a["rec/valid"].sum())
    for e in eps:
        rp = replay_episode(s, e, a)
        assert len(rp["mismatches"]) >= 19 and not any(rp["mismatches"].values()), rp["mismatches"]
        assert len(rp["states"]) == e["ticks"] + 1
    tampered = dict(a)
    tampered["rec/energy"] = a["rec/energy"].copy()
    tampered["rec/energy"][eps[0]["step_start"] + 1, eps[0]["slot"], 0] += 1
    assert replay_episode(s, eps[0], tampered)["mismatches"]["energy"] == 1    # the comparison is not vacuous


def test_attributed_detector_stream_equals_gen_disc_detect_on_replayed_family_worlds(tmp_path):
    """WS-DX's attributed detector (disc_metric.attributed_detector, aux = record_aux of the POOL worlds) inside the
    VecEnv stream, against gen.disc.detect run on the exactly replayed transitions of every episode."""
    from crucible6.discovery import disc_metric as DM
    from crucible6.gen import disc
    from crucible6.gen.disc.detect import detect
    n = trig = 0
    for mt in ("intake", "thermal"):
        fpool, recs = disc.build_pool(f"A-{mt}", 3, "val", workers=1, start=60)
        cfg = fpool.cfg
        fe = VecEnv(cfg, "jax", n_worlds=3, mode="intake", pool=fpool, horizon=cfg.horizon, order="sequential",
                    step_observer=provenance_observer(cfg, attributed_detector=DM.attributed_detector(cfg),
                                                      aux=DM.record_aux(recs))).functional()
        st = EvaluatorStream(tmp_path / mt, mt, cfg, fpool)
        FusedRunner(RandomLearner(cfg, 0), fe, RunConfig(experiment_id="test/v5", world_id=f"A-{mt}", run_id=mt,
                                                         out_dir=tmp_path / f"r-{mt}", max_transitions=3000,
                                                         rollout_steps=50, budgets=(), keep_checkpoints=False),
                    evaluator_stream=st).run()
        s = read_stream(tmp_path / mt)
        a = s.concat()
        for ep in world_episodes(s, a)[:6]:
            rp = replay_episode(s, ep, a)
            assert not any(rp["mismatches"].values())
            rec = recs[ep["pool_world"]]
            for i, t in enumerate(range(ep["step_start"], ep["step_end"])):
                one = lambda d: {k: np.asarray(v)[0] for k, v in d.items()}           # noqa: E731
                out = detect(cfg, rp["params"], rec, one(rp["states"][i]), one(rp["states"][i + 1]),
                             one(rp["events"][i]))
                exp = np.zeros(cfg.n_agents, bool)
                exp[out["agents"]] = True
                assert np.array_equal(a["rec/disc_agents"][t, ep["slot"]], exp)
                assert bool(a["world/disc_trigger"][t, ep["slot"]]) == out["trigger"]
                assert bool(a["world/disc_observed"][t, ep["slot"]]) == out["observed"]
                n += 1
                trig += int(out["trigger"])
    assert n > 1000 and trig >= 1                                      # (thermal: 1 attributed firing, fixed seeds)


def test_training_stream_feeds_the_d0_candidate_detector_with_exact_transitions(pool, tmp_path):
    """benchmarks.evaluator_stream.trajectory_record: a training stream as WS-DX's TrajectoryRecord (one column per
    world episode), read by the untargeted candidate detector; every occurrence carries the exact lifetime transition
    index of its tick and the column's checkpoint interval is recorded."""
    from crucible6.discovery.candidate_detector import CandidateDetector
    fe = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=pool, horizon=10, step_observer=OBS).functional()
    st = EvaluatorStream(tmp_path / "s", "d0", CFG, pool)
    FusedRunner(RandomLearner(CFG, 0), fe, RunConfig(experiment_id="test/v5", world_id="test/pool", run_id="d0",
                                                     out_dir=tmp_path / "d0", max_transitions=600, rollout_steps=10,
                                                     budgets=(300,), keep_checkpoints=False), evaluator_stream=st).run()
    s = read_stream(tmp_path / "s")
    a = s.concat()
    eps = world_episodes(s, a)
    tr = trajectory_record(s, eps, a)
    assert tr.B == len(eps) and tr.header["exact_transitions"] and tr.header["learner_id"] == "random"
    assert int(tr.rec["valid"].sum()) == int(a["rec/valid"].sum()) and tr.header["missing_fields"] == ["obs_proj"]
    for j, e in enumerate(eps):
        assert tr.exact_transition(0, j) == e["first_transition_index"]
        assert tr.header["columns"][j]["checkpoint_before"] == e["checkpoint_before"]
        np.testing.assert_array_equal(tr.params[j]["rx_reactants"], pool.params[e["pool_world"]]["rx_reactants"])
    cands = CandidateDetector(CFG).observe(tr)
    assert cands
    for c in cands:
        o = c.first_occurrence
        j, t = tr.header["aliases"].index(o["world"]), o["tick"]
        assert o["exact_transition"] == int(tr.rec["transition_index"][t, j]) and o["run_id"] == "d0"


def _toy_detector(n_out):
    def det(p, s0, s1, ev, cum):
        tried = (s0["agent_alive"] > 0) & (s1["agent_last_action"] == schema.a_react(CFG))
        cum2 = cum + tried.astype(jnp.int64)
        trig = jnp.any(tried, axis=-1)
        out = (trig, trig, cum2, jnp.any(cum2 > 1, axis=-1))
        return out + (tried,) if n_out == 5 else out
    return det


@pytest.mark.parametrize("n_out", [4, 5])
def test_memory_detector_hook_and_episode_memory(pool, n_out):
    fe = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=pool, horizon=10,
                step_observer=provenance_observer(CFG, detector=_toy_detector(n_out))).functional()
    es, _ = fe.reset(jax.random.PRNGKey(0))
    step = jax.jit(fe.step)
    react = schema.a_react(CFG)
    cum = np.zeros((2, 3), np.int64)
    for t in range(25):
        es, _, _, _, info = step(es, np.full((2, 3), react if t % 3 else 0, np.int32))
        ev = jax.device_get(info["ev"])
        tried = ev["react_tried"]
        np.testing.assert_array_equal(ev["disc_trigger"], tried.any(-1))
        cum = cum + tried
        np.testing.assert_array_equal(ev["disc_stage"], (cum > 1).any(-1))
        assert ("disc_agents" in ev) == (n_out == 5)
        if n_out == 5:
            np.testing.assert_array_equal(ev["disc_agents"], tried)
        cum = np.where(np.asarray(info["world_done"])[:, None], 0, cum)      # memory restarts with the episode
        np.testing.assert_array_equal(np.asarray(es["observer_state"]["cum"]), cum)


def test_attributed_detector_hook_gathers_aux_by_pool_world(pool):
    flag = np.array([True, False, True])

    def det(p, s0, s1, ev, aux):
        alive = s0["agent_alive"] > 0
        return alive & aux["flag"][:, None], aux["flag"], ~aux["flag"]

    fe = VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=pool, horizon=10,
                step_observer=provenance_observer(CFG, attributed_detector=det, aux={"flag": flag})).functional()
    es, _ = fe.reset(jax.random.PRNGKey(0))
    step = jax.jit(fe.step)
    seen = set()
    for t in range(40):
        w = np.asarray(es["slot_world"])
        es, _, _, _, info = step(es, np.zeros((2, 3), np.int32))
        ev = jax.device_get(info["ev"])
        np.testing.assert_array_equal(ev["slot_world"], w)
        np.testing.assert_array_equal(ev["disc_trigger"], flag[w])
        np.testing.assert_array_equal(ev["disc_observed"], ~flag[w])
        np.testing.assert_array_equal(ev["disc_agents"], ev["valid"] & flag[w][:, None])
        seen |= set(w.tolist())
    assert seen == {0, 1, 2}
    with pytest.raises(ValueError):                                    # one aux row per POOL world
        VecEnv(CFG, "jax", n_worlds=2, mode="viability", pool=pool, horizon=10,
               step_observer=provenance_observer(CFG, attributed_detector=det, aux={"flag": flag[:2]}))
    with pytest.raises(ValueError):
        provenance_observer(CFG, attributed_detector=det)              # aux required
    with pytest.raises(ValueError):
        provenance_observer(CFG, detector=det, attributed_detector=det, aux={"flag": flag})


def test_evaluation_streams_name_the_checkpoint(pool, tmp_path):
    from crucible6.benchmarks.runner import FrozenEvaluator
    fe = VecEnv(CFG, "jax", n_worlds=3, mode="viability", pool=pool, horizon=10, order="sequential",
                step_observer=OBS).functional()
    L = RecurrentPPO(CFG, 0, hp=SMALL)
    blob = L.save_checkpoint()
    for path in ("fused", "object"):
        fac = evaluation_stream_factory(tmp_path / path, CFG, pool, run_id="ev", experiment_id="test/v5")
        out = FrozenEvaluator(fe, lambda: RecurrentPPO(CFG, 0, hp=SMALL), path=path, stream_factory=fac)(
            blob, {"lifetime_transitions": 123})
        (p,) = out["evidence_paths"]
        s = read_stream(p)
        assert s.header["source"] == "evaluation" and not s.header["exact_transitions"]
        assert s.header["checkpoint"] == {"sha256": hashlib.sha256(blob).hexdigest(), "lifetime_transitions": 123}
        a = s.concat()
        assert int(a["rec/valid"].sum()) == out["evaluation_transitions"] and a["tick"].shape == (10, 3)
        eps = world_episodes(s, a)
        assert not any(replay_episode(s, eps[0], a)["mismatches"].values())
    with pytest.raises(ValueError):                                    # the eval env must compute the events
        FrozenEvaluator(VecEnv(CFG, "jax", n_worlds=3, mode="viability", pool=pool, horizon=10).functional(),
                        lambda: L, stream_factory=fac)


def test_knowledge_state_sha256_through_frozen_view():
    L = RecurrentPPO(CFG, 0, hp=SMALL)
    v = FrozenView(L)
    assert v.knowledge_state_sha256() == hashlib.sha256(L.knowledge_state()).hexdigest()
    v.close()

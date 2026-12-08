"""L2 v2 learner-side code (EL_L2v2_proposal.md section 10, approved; gates frozen at 373ba7a41):

* speech off: with the declared silence prior sym_silence_bias = 20 the symbol heads are silent at initialisation AND
  stay silent after PPO updates with a symbol-entropy bonus (the utterance cost stays ~0);
* the runner's --sym-silence-bias / --count-bonus are PopLearner options declared in the header and the identity;
* stats/n_agent_ep_pos counts the agent-episodes that end with positive ep_chem_net (toy with a known credit);
* the pool selector applies the v2 feasibility rule to a per-world witness record (stub record here until WS-CD's
  lands), refuses records that do not match the pool, and is recorded in the run identity;
* the stage-0 reader applies section 5 (rate, rising, survival) and the C1 -> C2 -> STOP decision.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from crucible6.env.functional import FunctionalEnv
from crucible6.learn import PPOHParams, PopLearner, PopulationSpec, make_pop_train
from crucible6.learn.toy import echo_world

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
HP = PPOHParams(lr=3e-3, n_steps=8, n_minibatches=2, update_epochs=2, hidden=32, conv_channels=4, vec_hidden=16,
                ent_coef=0.05)
L2_SEEDS = (1501527759, 931337497)          # admitted at the first try (tests/test_gen_l2.py ADMITTED)


def _speaking_toy():
    """echo_world with 2 utterance heads over 4 symbols (the learner's own speech is what is tested)."""
    fe = echo_world(n_worlds=4, n_agents=2)
    return fe._replace(utter_bandwidth=2, n_symbols=4)


def _sym_probs(PL, ls, fe):
    rng = np.random.default_rng(0)
    obs = {"grid": rng.random((4, 2, 3, 3, 1)).astype(np.float32), "vec": np.ones((4, 2, 2), np.float32)}
    return np.asarray(PL.policy_dist(ls, obs, None, first=np.ones((4, 2), bool))["symbol_probs"])


def test_silence_prior_20_is_silent_and_stays_silent_after_updates():
    fe = _speaking_toy()
    loud = PopLearner(fe, PopulationSpec("shared"), 0, hp=HP, sym_ent_coef=0.05)
    mute = PopLearner(fe, PopulationSpec("shared"), 0, hp=HP, sym_ent_coef=0.05, sym_silence_bias=20.0)
    p_loud = _sym_probs(loud, loud.init(n_worlds=4), fe)
    p0 = _sym_probs(mute, mute.init(n_worlds=4), fe)
    assert p_loud[..., 0].mean() < 0.4                                  # near-uniform heads speak (v1's 1.57 / tick)
    assert p0[..., 0].min() > 1.0 - 1e-7                                # 1 - 4 e^-20 at initialisation
    init, train = make_pop_train(fe, mute, n_steps=8)
    carry, m = train(init(mute.init(n_worlds=4), jax.random.PRNGKey(0)), 200)   # strong symbol-entropy bonus 0.05
    p1 = _sym_probs(mute, carry["ls"], fe)
    assert p1[..., 0].min() > 1.0 - 1e-6                                # still silent after 200 updates
    ls = carry["ls"]
    spoken = 0
    for k in range(20):                                                 # sampled utterances: silence only
        (a, u), ls = mute.act(ls, {"grid": np.zeros((4, 2, 3, 3, 1), np.float32),
                                   "vec": np.ones((4, 2, 2), np.float32)}, jax.random.PRNGKey(k))
        spoken += int(np.count_nonzero(np.asarray(u)))
    assert spoken == 0
    assert mute.header()["sym_silence_bias"] == 20.0
    assert mute.declared_priors()["architecture"]["symbol_silence_bias"] == 20.0


def test_runner_options_build_the_declared_learner():
    import l2_train as T
    cfg = T.family_cfg("M4-thermal-L2")
    PL = T.make_learner(cfg, "predictive", 0, 730, "shared", {}, 4, 20.0, True)
    h = PL.header()
    assert h["sym_silence_bias"] == 20.0 and h["count_bonus"] == PL.counter.declaration()
    assert h["prediction_head"]["window_stride"] == 4 and PL.counter.beta == 0.05
    P0 = T.make_learner(cfg, "predictive", 0, 730, "shared", {}, 4)
    assert P0.counter is None and "sym_silence_bias" not in P0.header() and "count_bonus" not in P0.header()


def _credit_toy(ep_len=4):
    """echo_world whose episode-end info carries ep_chem_net: +5 for slot 0, -3 for slot 1 (0 elsewhere)."""
    fe0 = echo_world(n_worlds=3, n_agents=2, ep_len=ep_len)

    def step(st, a, u):
        st2, obs, r, done, info = fe0.step(st, a, u)
        chem = jnp.where(done, jnp.asarray([5.0, -3.0])[None, :], 0.0)
        return st2, obs, r, done, dict(info, ep_chem_net=chem)
    return fe0._replace(step=step, info_keys=fe0.info_keys + ("ep_chem_net",))


def test_n_agent_ep_pos_counts_positive_credit_episodes():
    fe = _credit_toy(ep_len=4)
    PL = PopLearner(fe, PopulationSpec("shared"), 0, hp=HP)
    init, train = make_pop_train(fe, PL, n_steps=8)
    _, m = train(init(PL.init(n_worlds=3), jax.random.PRNGKey(0)), 3)
    n_ep, n_pos = np.asarray(m["stats/n_agent_ep"]), np.asarray(m["stats/n_agent_ep_pos"])
    assert np.array_equal(n_ep, np.full(3, 2 * 3 * 2.0))               # 2 episode ends x 3 worlds x 2 agents
    assert np.array_equal(n_pos, np.full(3, 2 * 3 * 1.0))              # only slot 0's episodes are positive
    assert np.allclose(np.asarray(m["stats/ep_chem_net_sum"]), 2 * 3 * (5.0 - 3.0))


# ------------------------------------------------------------------------------------------------ pool selection
@pytest.fixture(scope="module")
def l2_pool(tmp_path_factory):
    from crucible6.env.pool import WorldPool
    from crucible6.gen import l2
    from crucible6.gen.l2 import pools as LP
    cfg = l2.family_config_l2("M4-thermal-L2")
    ps, ss, sums, targets, progs = [], [], [], [], []
    for s in L2_SEEDS:
        p, s0, rep, used = l2.generate_admitted_l2(cfg, s, max_tries=1)
        ps.append(p)
        ss.append(s0)
        sums.append({"seed_requested": s, "seed_used": int(used)})
        targets.append(int(rep["l2"]["target"]))
        progs.append(rep["shuffle_programs"])
    base = WorldPool(cfg, list(L2_SEEDS), ps, ss, sums)
    d = tmp_path_factory.mktemp("l2pool")
    LP.save(d, "M4-thermal-L2-train", base, {"targets": targets, "programs": progs, "summaries": sums})
    return cfg, d, base, {"targets": targets, "programs": progs, "summaries": sums}


def _record(path, rows):
    path.write_text(json.dumps({"format": "stub (until WS-CD's record lands)", "worlds": rows}))
    return str(path)


def _rows(base, needs, success=(True, True)):
    return [{"split": "train", "index": i, "seed_used": int(base.seeds_used[i]), "success": bool(success[i]),
             "min_energy_needed": needs[i]} for i in range(len(base))]


def test_pool_selector_applies_the_rule_and_refuses_mismatches(l2_pool, tmp_path):
    import l2_train as T
    cfg, d, base, recs = l2_pool
    sel, srec, rec = T.select_worlds(base, recs, _record(tmp_path / "r.json", _rows(base, [120, 280])), "train")
    assert len(sel) == 1 and rec["kept_indices"] == [0] and rec["dropped"][0]["index"] == 1
    assert srec["targets"] == recs["targets"][:1] and rec["rule"]["max_energy_needed"] == 250
    sel, _, rec = T.select_worlds(base, recs, _record(tmp_path / "r2.json", _rows(base, [250, None], (True, False))),
                                  "train")
    assert rec["kept_indices"] == [0]                                   # 250 kept; a failed witness dropped
    rows = _rows(base, [120, 120])
    rows[1]["seed_used"] += 1
    with pytest.raises(SystemExit, match="seed_used"):
        T.select_worlds(base, recs, _record(tmp_path / "bad1.json", rows), "train")
    with pytest.raises(SystemExit, match="cover"):
        T.select_worlds(base, recs, _record(tmp_path / "bad2.json", _rows(base, [120, 120])[:1]), "train")
    rows = _rows(base, [120, 300])
    rows[1]["keep"] = True
    with pytest.raises(SystemExit, match="disagree"):
        T.select_worlds(base, recs, _record(tmp_path / "bad3.json", rows), "train")
    with pytest.raises(SystemExit, match="keeps no world"):
        T.select_worlds(base, recs, _record(tmp_path / "bad4.json", _rows(base, [300, 400])), "train")


def _run(out, pool_dir, *extra, timeout=900):
    env = {k: v for k, v in os.environ.items() if k != "XLA_FLAGS"}
    env.update(PYTHONPATH=f"{ROOT / 'src'}:{ROOT / 'scripts'}", CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu")
    cmd = [sys.executable, str(ROOT / "scripts" / "l2_train.py"), "--family", "M4-thermal-L2", "--pool-dir",
           str(pool_dir), "--arm", "predictive", "--pred-stride", "4", "--updates", "2", "--chunk", "1",
           "--ckpt-every", "2", "--n-worlds", "1", "--out", str(out), *extra,
           "--hp", "n_steps=12", "hidden=16", "conv_channels=4", "vec_hidden=8"]
    return subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)


def test_runner_records_selection_silence_and_bonus(l2_pool, tmp_path):
    cfg, d, base, recs = l2_pool
    rec = _record(tmp_path / "filter.json", _rows(base, [120, 280]))
    r = _run(tmp_path / "run", d, "--pool-select", rec, "--sym-silence-bias", "20", "--count-bonus")
    assert r.returncode == 0, r.stderr[-3000:]
    ident = json.loads((tmp_path / "run" / "identity.json").read_text())
    tp = ident["train_pool"]
    assert tp["n"] == 1 and tp["selection"]["kept_indices"] == [0] and tp["world_seeds"] == [L2_SEEDS[0]]
    assert tp["selection"]["record_sha256"] and tp["unfiltered_content_sha256"] != tp["content_sha256"]
    assert ident["sym_silence_bias"] == 20.0 and ident["count_bonus"]["beta"] == 0.05
    assert ident["learner_header"]["sym_silence_bias"] == 20.0 and "count_bonus" in ident["learner_header"]
    rows = [json.loads(l) for l in (tmp_path / "run" / "curve.jsonl").read_text().splitlines()]
    assert all("bonus_mean" in x for x in rows)
    sh = _run(tmp_path / "shuf", d, "--pool-select", rec, "--shuffled", "--sym-silence-bias", "20")
    assert sh.returncode == 0, sh.stderr[-3000:]
    assert json.loads((tmp_path / "shuf" / "identity.json").read_text())["train_pool"]["n"] == 5   # 1 world x 5
    bad = _run(tmp_path / "bad", d, "--pool-select", _record(tmp_path / "f2.json", _rows(base, [300, 300])))
    assert bad.returncode != 0 and "keeps no world" in bad.stderr and not (tmp_path / "bad" / "identity.json").exists()


# ------------------------------------------------------------------------------------------------ stage-0 reader
def _fake_run(d: Path, *, bonus: bool, rate_first: float, rate_last: float, ep_len: float, bias: float = 20.0):
    d.mkdir(parents=True)
    ident = {"family": "M4-thermal-L2", "arm": "predictive", "planned_updates": 730, "stop": 730, "signal": "intake",
             "population": "shared", "shuffled_mechanism": False, "sym_silence_bias": bias,
             "count_bonus": {"kind": "episodic SimHash count bonus"} if bonus else None,
             "prediction": {"window_stride": 4},
             "train_pool": {"selection": {"rule": {"name": "v2-feasibility/1"}}}}
    (d / "identity.json").write_text(json.dumps(ident))
    (d / "complete.json").write_text("{}")
    rows = []
    for u in range(1, 731):
        rate = rate_first if u <= 100 else rate_last if u > 630 else 0.0
        rows.append({"update": u, "stats/n_agent_ep": 100.0, "stats/n_agent_ep_pos": 100.0 * rate,
                     "stats/ep_len_sum": 100.0 * ep_len, "stats/ep_chem_net_sum": 0.0, "reward_mean": 0.0})
    (d / "curve.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return d


def test_stage0_reader(tmp_path):
    import l2_stage0 as S0
    ok = S0.read(_fake_run(tmp_path / "a", bonus=False, rate_first=0.0, rate_last=0.05, ep_len=160), False)
    assert ok["pass"] and ok["S0-a"]["pass"] and ok["S0-b"]["pass"] and ok["S0-c"]["pass"]
    low = S0.read(_fake_run(tmp_path / "b", bonus=False, rate_first=0.0, rate_last=0.02, ep_len=160), False)
    flat = S0.read(_fake_run(tmp_path / "c", bonus=False, rate_first=0.05, rate_last=0.05, ep_len=160), False)
    short = S0.read(_fake_run(tmp_path / "d", bonus=False, rate_first=0.0, rate_last=0.05, ep_len=145), False)
    assert not low["pass"] and not low["S0-a"]["pass"]
    assert not flat["pass"] and not flat["S0-b"]["pass"]
    assert not short["pass"] and not short["S0-c"]["pass"]                # 145 is not > 145
    loud = S0.read(_fake_run(tmp_path / "e", bonus=False, rate_first=0.0, rate_last=0.05, ep_len=160, bias=0.0),
                   False)
    assert not loud["valid"] and any("sym_silence_bias" in p for p in loud["problems"])
    c2ok = S0.read(_fake_run(tmp_path / "f", bonus=True, rate_first=0.0, rate_last=0.04, ep_len=150), True)
    wrong = S0.read(tmp_path / "f", False)                              # a bonus run read as C1 is refused
    assert c2ok["pass"] and not wrong["valid"]
    assert S0.decide(ok, c2ok) == "C1" and S0.decide(low, c2ok) == "C2" and S0.decide(low, flat) == "STOP"
